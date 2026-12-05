import json
import os
import re                     
import io 
from dotenv import load_dotenv
from datetime import datetime
import psycopg2
import time
import logging
import pandas as pd
import numpy as np
from collections import defaultdict
from dateutil.relativedelta import relativedelta
import subprocess
import math
import urllib.request
import urllib.error

from scipy.stats import binom  # <-- ΝΕΟ import

# --- Βιβλιοθήκες για ML και Ανάλυση ---
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfTransformer

# --- Imports από το project ---
from core.ml_operations.loader import load_codebert_model
from core.analysis.codebert_sliding_window import codebert_sliding_window
from config.settings import CLONED_REPO_BASE_PATH, CODEBERT_BASE_PATH

# Database connection settings
load_dotenv()
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


# Load model
model = load_codebert_model(CODEBERT_BASE_PATH, 27)

def get_db_connection():
    conn = psycopg2.connect(
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT
    )
    return conn

def create_tables():
    table_check_query = '''
    SELECT EXISTS (
        SELECT FROM information_schema.tables
        WHERE table_schema = 'public'
        AND table_name = 'repositories'
    );
    '''

    commands = [
        '''
        CREATE TABLE repositories (
            id SERIAL PRIMARY KEY,
            name VARCHAR(255) UNIQUE NOT NULL,
            url VARCHAR(255),
            organization VARCHAR(255),
            description TEXT,
            comments TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            analysis_status VARCHAR(255),
            analysis_start_time TIMESTAMP,
            analysis_end_time TIMESTAMP,
            analysis_progress INTEGER,
            analysis_error_message TEXT
        )
        ''',
        '''
        CREATE TABLE commits (
            id SERIAL PRIMARY KEY,
            repo_name VARCHAR(255),
            author VARCHAR(255),
            file_content TEXT,
            changed_lines INTEGER[],
            temp_filepath VARCHAR(255),
            timestamp TIMESTAMP,
            sha VARCHAR(255)
        )
        ''',
        '''
        CREATE TABLE analysis_results (
            id SERIAL PRIMARY KEY,
            repo_name VARCHAR(255),
            filename VARCHAR(255),
            author VARCHAR(255),
            timestamp TIMESTAMP,
            sha VARCHAR(255),
            detected_kus JSONB,
            elapsed_time FLOAT,
            ku_source VARCHAR(32) NOT NULL DEFAULT 'legacy'
        )
        '''
    ]

    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute(table_check_query)
        (table_exists,) = cur.fetchone()
        if table_exists:
            print("Tables already exist. Skipping table creation.")
            cur.execute("""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name='repositories' AND column_name='organization'
            """)
            if cur.fetchone() is None:
                print("Adding 'organization' column to existing 'repositories' table.")
                cur.execute("ALTER TABLE repositories ADD COLUMN organization VARCHAR(255);")
                conn.commit()
            # ΝΕΟ: Εφαρμογή migration για ku_source
            _apply_ku_source_migration(cur, conn)
            return

        for command in commands:
            cur.execute(command)
        # ΝΕΟ: Index για γρήγορα per-source queries
        cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_ku_source ON analysis_results (ku_source);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_repo_source ON analysis_results (repo_name, ku_source);")
        cur.close()
        conn.commit()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if conn is not None:
            conn.close()


# ΝΕΟ: Idempotent migration για ku_source — τρέχει σε υπάρχοντες πίνακες
def _apply_ku_source_migration(cur, conn):
    """
    Προσθέτει τη στήλη ku_source στον πίνακα analysis_results αν δεν υπάρχει.
    Backfill όλων των υπαρχόντων rows ως 'legacy'.
    """
    try:
        cur.execute("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name='analysis_results' AND column_name='ku_source'
        """)
        if cur.fetchone() is None:
            print("Adding 'ku_source' column to existing 'analysis_results' table...")
            cur.execute("""
                ALTER TABLE analysis_results
                ADD COLUMN ku_source VARCHAR(32) NOT NULL DEFAULT 'legacy';
            """)
            cur.execute("UPDATE analysis_results SET ku_source = 'legacy' WHERE ku_source IS NULL;")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_ku_source ON analysis_results (ku_source);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_repo_source ON analysis_results (repo_name, ku_source);")
            conn.commit()
            print("ku_source migration applied successfully.")
        else:
            print("ku_source column already exists — skipping migration.")
    except Exception as e:
        print(f"ku_source migration failed (safe to retry): {e}")
        conn.rollback()

def initialize_database():
    """
    Αρχικοποιεί τη βάση με seed data αν είναι άδεια.
    Χρησιμοποιεί το psql command για να εκτελέσει το SQL dump αξιόπιστα
    (streaming, όχι in-memory — αποφεύγει OOM για μεγάλα dumps).
    """
    conn = None
    cur = None
    seed_file = "/tmp/seed_data.sql"

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # Έλεγχος αν η βάση είναι ήδη γεμάτη
        cur.execute("SELECT COUNT(*) FROM repositories;")
        count = cur.fetchone()[0]

        if count > 0:
            logging.info(f"Η βάση δεδομένων έχει ήδη δεδομένα ({count} repos). Παραλείπεται η αρχικοποίηση.")
            return

        cur.close()
        conn.close()
        cur = None
        conn = None

        logging.info("Η βάση δεδομένων είναι άδεια. Λήψη δεδομένων seed από το Hugging Face...")

        # Download seed file
        seed_url = "https://huggingface.co/datasets/nnikolaidis/skillab-ku-analysis-2/resolve/main/seed_data.sql"
        urllib.request.urlretrieve(seed_url, seed_file)
        logging.info(f"Το αρχείο seed κατέβηκε στο {seed_file}.")

        # Εκτέλεση του SQL dump μέσω psql (αξιόπιστο για COPY/JSONB/dollar-quoted)
        logging.info("Φόρτωση δεδομένων στη βάση μέσω psql...")
        env = os.environ.copy()
        env["PGPASSWORD"] = DB_PASSWORD

        result = subprocess.run(
            [
                "psql",
                "-h", DB_HOST,
                "-p", str(DB_PORT),
                "-U", DB_USER,
                "-d", DB_NAME,
                "-f", seed_file,
                "-v", "ON_ERROR_STOP=0",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
        )

        if result.returncode != 0:
            logging.warning(f"Το psql επέστρεψε κωδικό {result.returncode}")
            logging.warning(f"stderr (last 2000 chars): {result.stderr[-2000:]}")
        else:
            logging.info("Τα δεδομένα seed φορτώθηκαν επιτυχώς.")

        # Νέα σύνδεση για το cleanup (apache repos)
        conn = get_db_connection()
        cur = conn.cursor()

        logging.info("Αφαιρούνται τα 'apache' repositories...")
        cur.execute("""
            DELETE FROM analysis_results
            WHERE repo_name IN (SELECT name FROM repositories WHERE organization = 'apache');
        """)
        cur.execute("""
            DELETE FROM commits
            WHERE repo_name IN (SELECT name FROM repositories WHERE organization = 'apache');
        """)
        cur.execute("DELETE FROM repositories WHERE organization = 'apache';")

        conn.commit()
        logging.info("Τα Apache repositories αφαιρέθηκαν.")

        # Backfill ku_source για seed data (όλα τα seed rows είναι legacy)
        cur.execute("UPDATE analysis_results SET ku_source = 'legacy' WHERE ku_source IS NULL OR ku_source = '';")
        conn.commit()

        # Επαλήθευση
        cur.execute("SELECT organization, COUNT(*) FROM repositories GROUP BY organization;")
        for org, cnt in cur.fetchall():
            logging.info(f"  Οργανισμός: {org}, Repositories: {cnt}")

        # Καθαρισμός
        if os.path.exists(seed_file):
            os.remove(seed_file)
            logging.info(f"Αφαιρέθηκε το προσωρινό αρχείο: {seed_file}")

    except urllib.error.URLError as e:
        logging.critical(f"Αποτυχία λήψης seed: {e.reason}")
        raise
    except subprocess.TimeoutExpired:
        logging.critical("Timeout κατά την εκτέλεση του psql (>30 λεπτά).")
        raise
    except FileNotFoundError as e:
        logging.critical(f"Δεν βρέθηκε εκτελέσιμο/αρχείο: {e}. Είναι εγκατεστημένο το psql στο container;")
        raise
    except psycopg2.Error as e:
        logging.exception(f"Σφάλμα PostgreSQL: {e}")
        if conn:
            conn.rollback()
        raise
    except Exception as e:
        logging.exception("Μη αναμενόμενο σφάλμα κατά την αρχικοποίηση:")
        if conn:
            conn.rollback()
        raise
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()

def save_repo_to_db(name, url=None, organization=None, description=None, comments=None):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('''
            INSERT INTO repositories (name, url, organization, description, comments)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (name) DO UPDATE
            SET url = EXCLUDED.url,
                organization = EXCLUDED.organization,
                description = EXCLUDED.description,
                comments = EXCLUDED.comments,
                updated_at = CURRENT_TIMESTAMP
        ''', (name, url, organization, description, comments))
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        conn.close()

def delete_repo_from_db(repo_name):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('DELETE FROM analysis_results WHERE repo_name = %s', (repo_name,))
        cur.execute('DELETE FROM commits WHERE repo_name = %s', (repo_name,))
        cur.execute('DELETE FROM repositories WHERE name = %s', (repo_name,))
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"An error occurred: {e}")
        raise e
    finally:
        conn.close()

def get_all_repos_from_db(organization=None):
    """
    Returns the repositories (optionally of one organization), ordered by
    development activity: most Detector17-analysed commits in the last
    12 months first, then most contributors, then name.
    Repositories without any Detector17 analysis get 0 and go last.
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                base_query = '''
                    SELECT r.name, r.url, r.organization, r.description, r.comments,
                           r.created_at, r.updated_at,
                           r.analysis_status, r.analysis_start_time, r.analysis_end_time,
                           r.analysis_progress, r.analysis_error_message,
                           COALESCE(a.recent_commits, 0) AS recent_commits,
                           COALESCE(a.contributors, 0)   AS contributors
                    FROM repositories r
                    LEFT JOIN (
                        SELECT repo_name,
                               COUNT(DISTINCT sha) FILTER (
                                   WHERE timestamp >= NOW() - INTERVAL '12 months'
                               ) AS recent_commits,
                               COUNT(DISTINCT author) AS contributors
                        FROM analysis_results
                        WHERE ku_source = 'detector17'
                        GROUP BY repo_name
                    ) a ON a.repo_name = r.name
                '''

                params = []

                if organization:
                    base_query += " WHERE r.organization = %s"
                    params.append(organization)

                base_query += " ORDER BY recent_commits DESC, contributors DESC, r.name;"

                cur.execute(base_query, tuple(params))

                rows = cur.fetchall()
                repos = []
                for row in rows:
                    repo = {
                        "name": row[0],
                        "url": row[1],
                        "organization": row[2],
                        "description": row[3],
                        "comments": row[4],
                        "created_at": row[5].isoformat() if row[5] else None,
                        "updated_at": row[6].isoformat() if row[6] else None,
                        "analysis_status": row[7],
                        "analysis_start_time": row[8].isoformat() if row[8] else None,
                        "analysis_end_time": row[9].isoformat() if row[9] else None,
                        "analysis_progress": row[10],
                        "analysis_error_message": row[11],
                        "recent_commits": int(row[12]),
                        "contributors": int(row[13]),
                    }
                    repos.append(repo)
                return repos
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

def save_commits_to_db(repo_name, commits):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        for commit in commits:
            cur.execute('''
                INSERT INTO commits (repo_name, sha, author, file_content, changed_lines, temp_filepath, timestamp)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            ''', (
                repo_name,
                commit.get('sha'),
                commit.get('author'),
                commit.get('file_content'),
                commit.get('changed_lines'),
                commit.get('temp_filepath'),
                commit.get('timestamp')
            ))
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        conn.close()

def get_commits_from_db(repo_name):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('''
            SELECT sha, author, file_content, changed_lines, temp_filepath, timestamp
            FROM commits
            WHERE repo_name = %s
        ''', (repo_name,))
        rows = cur.fetchall()
        cur.close()

        commits = []
        for row in rows:
            commit = {
                "sha": row[0],
                "author": row[1],
                "file_content": row[2],
                "changed_lines": row[3],
                "temp_filepath": row[4],
                "timestamp": row[5]
            }
            commits.append(commit)

        return commits
    except Exception as e:
        print(f"An error occurred: {e}")
        return []
    finally:
        conn.close()


def getdetected_kus(organization=None):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        if organization:
            cur.execute('''
                SELECT ar.detected_kus, ar.author
                FROM analysis_results ar
                JOIN repositories r ON ar.repo_name = r.name
                WHERE r.organization = %s AND ar.ku_source = 'legacy'
            ''', (organization,))
        else:
            cur.execute('''
                SELECT detected_kus, author
                FROM analysis_results
                WHERE ku_source = 'legacy'
            ''')

        rows = cur.fetchall()

        detected_kus_list = []
        for row in rows:
            detected_kus = json.loads(json.dumps(row[0]))
            author = row[1]
            detected_kus_list.append({"kus": detected_kus, "author": author})

        cur.close()
        return detected_kus_list

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

    finally:
        conn.close()


def save_analysis_to_db(repo_name, file_data):
    """
    Legacy save — writes with ku_source='legacy'.
    Το νέο Detector17 χρησιμοποιεί save_analysis_to_db_with_source() από data_db_detector17.
    """
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        detected_kus_serialized = json.dumps(file_data["detected_kus"], default=str)
        timestamp_serialized = file_data["timestamp"].isoformat() if isinstance(file_data["timestamp"], datetime) else file_data["timestamp"]

        cur.execute('''
            INSERT INTO analysis_results (repo_name, filename, author, timestamp, sha, detected_kus, elapsed_time, ku_source)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'legacy')
        ''', (
            repo_name,
            file_data["filename"],
            file_data["author"],
            timestamp_serialized,
            file_data["sha"],
            detected_kus_serialized,
            file_data["elapsed_time"]
        ))

        conn.commit()
        cur.close()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        conn.close()


def get_analysis_from_db(repo_name):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute('''
            SELECT filename, author, timestamp, sha, detected_kus, elapsed_time
            FROM analysis_results
            WHERE repo_name = %s AND ku_source = 'legacy'
        ''', (repo_name,))
        rows = cur.fetchall()

        analysis_data = []

        for row in rows:
            filename, author, timestamp, sha, detected_kus, elapsed_time = row

            if isinstance(detected_kus, str):
                detected_kus_deserialized = json.loads(detected_kus)
            else:
                detected_kus_deserialized = detected_kus

            timestamp_deserialized = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else timestamp

            analysis_data.append({
                "filename": filename,
                "author": author,
                "timestamp": timestamp_deserialized.isoformat() if timestamp_deserialized else None,
                "sha": sha,
                "detected_kus": detected_kus_deserialized,
                "elapsed_time": elapsed_time
            })

        cur.close()

        return analysis_data

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

    finally:
        conn.close()


def get_allanalysis_from_db(organization=None):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        base_query = '''
            SELECT ar.filename, ar.author, ar.timestamp, ar.sha, ar.detected_kus, ar.elapsed_time
            FROM analysis_results ar
            JOIN repositories r ON ar.repo_name = r.name
            WHERE ar.ku_source = 'legacy'
        '''

        params = []
        if organization:
            base_query += " AND r.organization = %s"
            params.append(organization)

        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()

        analysis_data = []

        for row in rows:
            filename, author, timestamp, sha, detected_kus, elapsed_time = row

            if isinstance(detected_kus, str):
                detected_kus_deserialized = json.loads(detected_kus)
            else:
                detected_kus_deserialized = detected_kus

            timestamp_str = timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp)

            analysis_data.append({
                "filename": filename,
                "author": author,
                "timestamp": timestamp_str,
                "sha": sha,
                "detected_kus": detected_kus_deserialized,
                "elapsed_time": elapsed_time
            })

        cur.close()

        return analysis_data

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

    finally:
        conn.close()

def get_commits_timestamps_from_db(repo_name):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute('''
            SELECT DISTINCT timestamp
            FROM analysis_results
            WHERE repo_name = %s AND ku_source = 'legacy'
            ORDER BY timestamp ASC
        ''', (repo_name,))

        rows = cur.fetchall()
        cur.close()

        timestamps = [row[0].isoformat() for row in rows]

        return timestamps
    except Exception as e:
        print(f"An error occurred: {e}")
        return None
    finally:
        conn.close()

def get_analysis_withsha_db(sha):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute('''
            SELECT filename, author, timestamp, sha, detected_kus, elapsed_time
            FROM analysis_results
            WHERE sha = %s AND ku_source = 'legacy'
        ''', (sha,))
        rows = cur.fetchall()

        analysis_data = []

        for row in rows:
            filename, author, timestamp, sha, detected_kus, elapsed_time = row

            if isinstance(detected_kus, str):
                detected_kus_deserialized = json.loads(detected_kus)
            else:
                detected_kus_deserialized = detected_kus

            timestamp_deserialized = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else timestamp

            analysis_data.append({
                "filename": filename,
                "author": author,
                "timestamp": timestamp_deserialized.isoformat() if timestamp_deserialized else None,
                "sha": sha,
                "detected_kus": detected_kus_deserialized,
                "elapsed_time": elapsed_time
            })

        cur.close()

        return analysis_data

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

    finally:
        conn.close()

def update_analysis_status(repo_name, status, start_time=None, end_time=None, progress=None, error_message=None):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('''
            UPDATE repositories
            SET analysis_status = %s,
                analysis_start_time = %s,
                analysis_end_time = %s,
                analysis_progress = %s,
                analysis_error_message = %s
            WHERE name = %s
        ''', (status, start_time, end_time, progress, error_message, repo_name))
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"An error occurred updating analysis status: {e}")
    finally:
        conn.close()

def get_analysis_status(repo_name):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('''
            SELECT analysis_status, analysis_start_time, analysis_end_time, analysis_progress, analysis_error_message
            FROM repositories
            WHERE name = %s
        ''', (repo_name,))
        result = cur.fetchone()
        cur.close()
        if result:
            status, start_time, end_time, progress, error_message = result
            return {
                "status": status,
                "start_time": start_time.isoformat() if start_time else None,
                "end_time": end_time.isoformat() if end_time else None,
                "progress": progress,
                "error_message": error_message
            }
        else:
            return None
    except Exception as e:
        print(f"An error occurred getting analysis status: {e}")
        return None


def analyze_repository_background(repo_name, files):
    analysis_results = []
    total_files = len(files)
    analyzed_files_count = 0
    start_time = datetime.datetime.now()

    logging.info(f"Starting analysis for repository: {repo_name}")
    update_analysis_status(repo_name, 'in-progress', start_time=start_time, progress=0)

    for file in files.values():
        try:
            logging.debug(f"Analyzing file: {file.filename}")
            file_start_time = time.time()
            results = codebert_sliding_window([file], 35, 35, 1, 25, model)
            file_end_time = time.time()
            elapsed_time = file_end_time - file_start_time

            if isinstance(file.timestamp, datetime.datetime):
                timestmp = file.timestamp.isoformat()
            else:
                timestmp = file.timestamp

            file_data = {
                "filename": file.filename,
                "author": file.author,
                "timestamp": timestmp,
                "sha": file.sha,
                "detected_kus": file.ku_results,
                "elapsed_time": elapsed_time
            }
            analysis_results.append(file_data)
            analyzed_files_count += 1
            logging.info(f"Successfully analyzed file {analyzed_files_count}/{total_files}: {file.filename}")

            save_analysis_to_db(repo_name, file_data)

            progress = int((analyzed_files_count / total_files) * 100)
            update_analysis_status(repo_name, 'in-progress', start_time=start_time, progress=progress)

            print(f"Yielding: {json.dumps({'progress': progress, 'file_data': file_data})}")
            yield f"data: {json.dumps({'progress': progress, 'file_data': file_data})}\n\n"

        except Exception as e:
            logging.exception(
                f"Error analyzing file: {file.filename}. Total analyzed before error: {analyzed_files_count}.")
            update_analysis_status(repo_name, 'error', start_time=start_time, end_time=datetime.datetime.now(),
                                   error_message=str(e))
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return

    end_time = datetime.datetime.now()
    logging.info(f"Analysis completed for repository: {repo_name}. Total files analyzed: {len(analysis_results)}")
    update_analysis_status(repo_name, 'completed', start_time=start_time, end_time=end_time, progress=100)
    yield f"data: {json.dumps({'progress': 100, 'message': 'Analysis completed'})}\n\n"

def get_ku_counts_from_db(organization=None):
    base_query = """
        SELECT
            ku.key AS ku_id,
            COUNT(*) AS ku_count
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name,
            LATERAL jsonb_each_text(ar.detected_kus) AS ku
        WHERE
            ku.value = '1' AND ar.ku_source = 'legacy'
    """
    params = []
    if organization:
        base_query += " AND r.organization = %s"
        params.append(organization)

    base_query += """
        GROUP BY
            ku_id
        ORDER BY
            ku_count DESC;
    """

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()
        ku_counts = [{"ku_id": row[0], "count": int(row[1])} for row in rows]
        return ku_counts
    except Exception as e:
        print(f"An error occurred while getting KU counts: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()

def get_organization_project_counts(organization=None):
    base_query = """
        SELECT
            organization,
            COUNT(*) AS project_count
        FROM
            repositories
        WHERE
            organization IS NOT NULL AND organization != ''
    """
    params = []
    if organization:
        base_query += " AND organization = %s"
        params.append(organization)

    base_query += """
        GROUP BY
            organization
        ORDER BY
            project_count DESC;
    """

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()

        org_counts = [{"organization": row[0], "count": row[1]} for row in rows]
        return org_counts

    except Exception as e:
        print(f"An error occurred while getting organization counts: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()

def get_ku_counts_by_organization(organization=None):
    base_query = """
        SELECT
            r.organization,
            ku.key AS ku_id,
            COUNT(*) AS ku_count
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name,
            LATERAL jsonb_each_text(ar.detected_kus) AS ku
        WHERE
            r.organization IS NOT NULL AND r.organization != '' AND ku.value = '1'
            AND ar.ku_source = 'legacy'
    """
    params = []
    if organization:
        base_query += " AND r.organization = %s"
        params.append(organization)

    base_query += """
        GROUP BY
            r.organization, ku_id
        ORDER BY
            r.organization, ku_count DESC;
    """

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()

        organizations_data = {}
        for row in rows:
            org_name, ku_id, ku_count = row
            if org_name not in organizations_data:
                organizations_data[org_name] = {
                    "organization": org_name,
                    "ku_counts": []
                }
            organizations_data[org_name]["ku_counts"].append({
                "ku_id": ku_id,
                "count": ku_count
            })
        return list(organizations_data.values())

    except Exception as e:
        print(f"An error occurred while getting KU counts by organization: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()

def get_monthly_analysis_counts_by_org(organization=None):
    base_query = """
        SELECT
            r.organization,
            DATE_TRUNC('month', ar.timestamp)::date AS analysis_month,
            COUNT(ar.id) AS analysis_count
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name
        WHERE
            r.organization IS NOT NULL AND r.organization != ''
            AND ar.ku_source = 'legacy'
    """
    params = []
    if organization:
        base_query += " AND r.organization = %s"
        params.append(organization)

    base_query += """
        GROUP BY
            r.organization, analysis_month
        ORDER BY
            r.organization, analysis_month;
    """

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()

        organizations_data = {}
        for row in rows:
            org_name, month_date, analysis_count = row
            if org_name not in organizations_data:
                organizations_data[org_name] = {
                    "organization": org_name,
                    "monthly_counts": []
                }
            organizations_data[org_name]["monthly_counts"].append({
                "month": month_date.strftime('%Y-%m'),
                "count": analysis_count
            })
        return list(organizations_data.values())

    except Exception as e:
        print(f"An error occurred while getting monthly analysis counts by org: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()

def get_ku_counts_per_repository(organization=None):
    base_query = """
        SELECT
            ar.repo_name,
            ku.key AS ku_id,
            COUNT(*) as ku_count
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name,
            LATERAL jsonb_each_text(ar.detected_kus) AS ku
        WHERE
            ku.value = '1' AND ar.ku_source = 'legacy'
    """
    params = []
    if organization:
        base_query += " AND r.organization = %s"
        params.append(organization)

    base_query += """
        GROUP BY
            ar.repo_name, ku_id;
    """

    repos_with_ku_counts = defaultdict(dict)
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()

        for repo_name, ku_id, ku_count in rows:
            repos_with_ku_counts[repo_name][ku_id] = ku_count

        return dict(repos_with_ku_counts)

    except Exception as e:
        logging.error(f"An error occurred while getting KU counts per repository: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()


def cluster_repositories_by_kus(num_clusters: int, organization=None):
    try:
        repos_data = get_ku_counts_per_repository(organization=organization)
        if not repos_data or len(repos_data) < num_clusters:
            raise ValueError("Not enough repositories with detected KUs to form the requested number of clusters.")

        repo_names = list(repos_data.keys())

        all_kus = sorted(list(set.union(*(set(d.keys()) for d in repos_data.values()))))
        df = pd.DataFrame(0, index=repo_names, columns=all_kus, dtype=np.int32)
        for repo, ku_counts in repos_data.items():
            for ku, count in ku_counts.items():
                df.loc[repo, ku] = count

        tfidf_transformer = TfidfTransformer()
        tfidf_matrix = tfidf_transformer.fit_transform(df)

        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')
        cluster_labels = kmeans.fit_predict(tfidf_matrix)

        pca = PCA(n_components=2, random_state=42)
        coordinates_2d = pca.fit_transform(tfidf_matrix.toarray())

        results = []
        for repo_name, cluster_label, coords in zip(repo_names, cluster_labels, coordinates_2d):
            results.append({
                "repo_name": repo_name,
                "cluster": int(cluster_label),
                "coordinates": {
                    "x": float(coords[0]),
                    "y": float(coords[1])
                }
            })

        return results

    except ValueError as ve:
        logging.warning(f"Clustering validation error: {ve}")
        raise ve
    except Exception as e:
        logging.exception(f"An unexpected error occurred during K-Means clustering: {e}")
        return None

def get_entire_analysis_table():
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute('''
            SELECT id, repo_name, filename, author, timestamp, sha, detected_kus, elapsed_time
            FROM analysis_results
            WHERE ku_source = 'legacy'
            ORDER BY repo_name, timestamp;
        ''')
        rows = cur.fetchall()
        cur.close()

        all_results = []

        for row in rows:
            (id, repo_name, filename, author, timestamp, sha, detected_kus, elapsed_time) = row

            timestamp_str = timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp)

            all_results.append({
                "id": id,
                "repo_name": repo_name,
                "filename": filename,
                "author": author,
                "timestamp": timestamp_str,
                "sha": sha,
                "detected_kus": detected_kus,
                "elapsed_time": elapsed_time
            })

        return all_results

    except Exception as e:
        print(f"An error occurred while fetching the entire analysis_results table: {e}")
        return None

    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()


def get_analysis_results(start_date_str=None, end_date_str=None, organization=None):
    try:
        base_query = '''
            SELECT
                ar.id,
                ar.repo_name,
                r.organization,
                ar.filename,
                ar.author,
                ar.timestamp,
                ar.sha,
                ar.detected_kus,
                ar.elapsed_time
            FROM
                analysis_results ar
            JOIN
                repositories r ON ar.repo_name = r.name
            WHERE
                ar.ku_source = 'legacy'
        '''

        conditions = []
        params = []

        if start_date_str:
            start_date = datetime.strptime(start_date_str, '%Y-%m')
            conditions.append("ar.timestamp >= %s")
            params.append(start_date)

        if end_date_str:
            end_date_exclusive = datetime.strptime(end_date_str, '%Y-%m') + relativedelta(months=1)
            conditions.append("ar.timestamp < %s")
            params.append(end_date_exclusive)

        if organization:
            conditions.append("r.organization = %s")
            params.append(organization)

        if conditions:
            base_query += " AND " + " AND ".join(conditions)

        base_query += " ORDER BY ar.repo_name, ar.timestamp;"

        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute(base_query, tuple(params))

        rows = cur.fetchall()
        cur.close()

        all_results = []
        for row in rows:
            (id, repo_name, org, filename, author, timestamp, sha, detected_kus, elapsed_time) = row

            timestamp_str = timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp)

            all_results.append({
                "id": id,
                "repo_name": repo_name,
                "organization": org,
                "filename": filename,
                "author": author,
                "timestamp": timestamp_str,
                "sha": sha,
                "detected_kus": detected_kus,
                "elapsed_time": elapsed_time
            })

        return all_results

    except Exception as e:
        print(f"An error occurred while fetching analysis_results: {e}")
        return None

    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# ΒΟΗΘΗΤΙΚΗ ΣΥΝΑΡΤΗΣΗ: Υπολογισμός πιθανότητας απώλειας με το 20% threshold
# ─────────────────────────────────────────────────────────────────────────────

def _probability_of_loss(emps: int, p_individual_leave: float = 0.1, threshold_pct: float = 0.20) -> float:
    """
    Υπολογίζει την πιθανότητα να φύγει τουλάχιστον το `threshold_pct` (π.χ. 20%)
    των employees που κατέχουν ένα KU.
    """
    if emps == 0:
        return 0.0

    k = max(1, math.ceil(threshold_pct * emps))
    p_loss = 1.0 - binom.cdf(k - 1, n=emps, p=p_individual_leave)
    return p_loss

def calculate_risks(organization=None, repo_name=None, active_since=None):
    """
    Calculates KU Risk (per Knowledge Unit) — ΜΟΝΟ για legacy KUs.

    SCOPE:
      - files/impact → μόνο η ΤΡΕΧΟΥΣΑ έκδοση κάθε αρχείου (latest ανά filename).
        Αρχεία που δεν υπάρχουν πια στο codebase δεν μετρώνται.
      - authors/employee_count → οι ιστορικοί contributors των αρχείων που
        έχουν το KU στην τρέχουσα έκδοση.
      - active_since (datetime.date, optional) → μετράνε μόνο όσοι έχουν
        τουλάχιστον ένα commit στο scope από αυτή την ημερομηνία και μετά.
        Αν για ένα KU δεν μένει κανένας ενεργός γνώστης, η γνώση έχει ήδη
        χαθεί: probability_of_loss = 1 και orphaned = True.

    Το employee-level risk δεν υπολογίζεται πλέον εδώ — χρησιμοποιείται
    το Impact@Loss. Επιστρέφεται κενό dict για συμβατότητα.
    """
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        base_query = '''
            SELECT ar.filename, ar.author, ar.detected_kus, ar.timestamp
            FROM analysis_results ar
            JOIN repositories r ON ar.repo_name = r.name
            WHERE ar.ku_source = 'legacy'
        '''

        conditions = []
        params = []
        if organization:
            conditions.append("r.organization = %s")
            params.append(organization)
        if repo_name:
            conditions.append("ar.repo_name = %s")
            params.append(repo_name)

        if conditions:
            base_query += " AND " + " AND ".join(conditions)

        cur.execute(base_query, tuple(params))
        analysis_data = cur.fetchall()
        cur.close()
        conn.close()

        if not analysis_data:
            return {"ku_risk": {}, "employee_risk": {}}

        # (0) Ενεργοί contributors: τελευταίο commit στο scope >= active_since
        active_authors = None
        if active_since is not None:
            since_dt = datetime.combine(active_since, datetime.min.time())
            last_seen = {}
            for _, author, _, ts in analysis_data:
                if ts is None:
                    continue
                ts_naive = ts.replace(tzinfo=None) if ts.tzinfo else ts
                if author not in last_seen or ts_naive > last_seen[author]:
                    last_seen[author] = ts_naive
            active_authors = {a for a, ts in last_seen.items() if ts >= since_dt}

        # (1) Τρέχουσα έκδοση: latest row ανά filename → ποια KUs έχει το αρχείο ΤΩΡΑ
        latest_by_file = {}   # filename -> (timestamp, detected_kus)
        # (2) Ιστορικοί (ή μόνο οι ενεργοί) authors ανά filename
        authors_by_file = defaultdict(set)   # filename -> {authors}

        for filename, author, detected_kus, ts in analysis_data:
            if active_authors is None or author in active_authors:
                authors_by_file[filename].add(author)
            if filename not in latest_by_file or ts > latest_by_file[filename][0]:
                latest_by_file[filename] = (ts, detected_kus)

        total_files = len(latest_by_file)   # αρχεία τρέχουσας έκδοσης
        if total_files == 0:
            return {"ku_risk": {}, "employee_risk": {}}

        knowledge_units = defaultdict(lambda: {'files': set(), 'authors': set()})
        for filename, (ts, detected_kus) in latest_by_file.items():
            if isinstance(detected_kus, str):
                detected_kus = json.loads(detected_kus)
            for ku, is_present in detected_kus.items():
                if int(is_present) == 1:
                    knowledge_units[ku]['files'].add(filename)
                    knowledge_units[ku]['authors'].update(authors_by_file[filename])

        ku_risk_results = {}
        for ku, data in knowledge_units.items():
            emps = len(data['authors'])
            freq = len(data['files'])            # distinct τρέχοντα αρχεία με το KU
            orphaned = emps == 0                 # μόνο με active_since μπορεί να συμβεί
            p_L = 1.0 if orphaned else _probability_of_loss(emps)
            impact = freq / total_files          # ∈ [0, 1]
            ku_risk = p_L * impact
            ku_risk_results[ku] = {
                "ku_risk": ku_risk,
                "probability_of_loss": p_L,
                "impact": impact,
                "employee_count": emps,
                "file_frequency": freq,
                "employees_at_risk_threshold": max(1, math.ceil(0.20 * emps)) if emps else 0,
                "orphaned": orphaned,
                "active_since": active_since.isoformat() if active_since else None,
            }

        return {
            "ku_risk": ku_risk_results,
            "employee_risk": {}   # deprecated — χρησιμοποιείται το Impact@Loss
        }

    except Exception as e:
        logging.exception("An error occurred during risk calculation")
        return {"error": str(e)}
    
def get_ku_counts_by_developer(developer_name, organization=None):
    all_kus = {f"K{i}": 0 for i in range(1, 28)}

    base_query = """
        SELECT
            ku.key AS ku_name,
            COUNT(DISTINCT ar.filename) AS file_count
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name,
            LATERAL jsonb_each_text(ar.detected_kus) AS ku
        WHERE
            ar.author = %s
            AND ku.value = '1'
            AND ar.ku_source = 'legacy'
    """
    params = [developer_name]

    if organization:
        base_query += " AND r.organization = %s"
        params.append(organization)

    base_query += """
        GROUP BY
            ku_name;
    """

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()

        for ku_name, file_count in rows:
            if ku_name in all_kus:
                all_kus[ku_name] = 1

        return all_kus

    except Exception as e:
        logging.error(f"An error occurred while getting KU counts for developer {developer_name}: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()


def get_all_developer_ku_vectors(start_date_str=None, end_date_str=None, organization=None):
    base_query = """
        SELECT
            ar.author,
            r.name,
            r.organization,
            ARRAY_AGG(DISTINCT ku.key ORDER BY ku.key) as present_kus
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name,
            LATERAL jsonb_each_text(ar.detected_kus) AS ku
    """

    conditions = ["ku.value = '1'", "ar.ku_source = 'legacy'"]
    params = []

    if start_date_str:
        try:
            start_date = datetime.strptime(start_date_str, '%Y-%m')
            conditions.append("ar.timestamp >= %s")
            params.append(start_date)
        except ValueError:
            logging.warning(f"Invalid start_date format provided: {start_date_str}")
            pass

    if end_date_str:
        try:
            end_date_exclusive = datetime.strptime(end_date_str, '%Y-%m') + relativedelta(months=1)
            conditions.append("ar.timestamp < %s")
            params.append(end_date_exclusive)
        except ValueError:
            logging.warning(f"Invalid end_date format provided: {end_date_str}")
            pass

    if organization:
        conditions.append("r.organization = %s")
        params.append(organization)

    if conditions:
        base_query += " WHERE " + " AND ".join(conditions)

    base_query += """
        GROUP BY
            ar.author, r.name, r.organization
        ORDER BY
            ar.author, r.name;
    """

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute(base_query, tuple(params))
        rows = cur.fetchall()
        cur.close()

        results = []
        all_kus_template = {f"K{i}": 0 for i in range(1, 28)}

        for author, repo_name, organization_val, present_kus_list in rows:
            ku_vector = all_kus_template.copy()

            if present_kus_list:
                for ku in present_kus_list:
                    if ku in ku_vector:
                        ku_vector[ku] = 1

            results.append({
                "developer_name": author,
                "organization": organization_val,
                "repo_name": repo_name,
                "ku_vector": ku_vector
            })

        return results

    except Exception as e:
        logging.error(f"An error occurred while getting KU vectors for all developers: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()

def get_ku_skills_by_organization(organization_name):
    sql_query = """
        SELECT
            ku.key AS ku_name,
            COUNT(DISTINCT ar.filename) AS total_files,
            COUNT(DISTINCT ar.author) AS total_authors
        FROM
            analysis_results ar
        JOIN
            repositories r ON ar.repo_name = r.name,
            LATERAL jsonb_each_text(ar.detected_kus) AS ku
        WHERE
            r.organization = %s
            AND ku.value = '1'
            AND ar.ku_source = 'legacy'
        GROUP BY
            ku_name
        ORDER BY
            ku_name;
    """
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(sql_query, (organization_name,))
        rows = cur.fetchall()
        cur.close()

        skills_data = [
            {"ku_name": row[0], "total_files": int(row[1]), "total_authors": int(row[2])}
            for row in rows
        ]
        return skills_data

    except Exception as e:
        logging.error(f"An error occurred while getting KU skills for organization {organization_name}: {e}")
        return None
    finally:
        if 'conn' in locals() and conn is not None:
            conn.close()


# ═════════════════════════════════════════════════════════════════════════
# ΝΕΟ — Impact@Loss (per-employee knowledge-concentration score)
# ─────────────────────────────────────────────────────────────────────────
# Αντικαθιστά ΜΟΝΟ εννοιολογικά το absolute_employee_risk (που βασιζόταν
# σε Δ risk = risk_after − risk_before και μπορούσε να γίνει αρνητικό λόγω
# μη-μονοτονικής συμπεριφοράς του binomial P(X≥k) όταν αλλάζουν ΚΑΙ n ΚΑΙ k).
# Ο legacy υπολογισμός (calculate_risks) ΔΕΝ τροποποιείται — παραμένει
# διαθέσιμος στα /ku_risk και /employee_risk για πλήρη συμβατότητα.
#
# Για κάθε author και κάθε KU στο οποίο έχει συνεισφέρει:
#     KU_mine[i]       = COUNT(DISTINCT filename) όπου author=X και KU[i]=1
#     KU_total[i]      = COUNT(DISTINCT filename) όπου KU[i]=1
#     total_files      = COUNT(DISTINCT filename) στο scope (org/repo)
#     my_importance[i] = KU_mine[i] / KU_total[i]
#     IMPACT[i]        = KU_total[i] / total_files
#     Impact@Loss      = AVG_i( my_importance[i] × IMPACT[i] )
#
# Ιδιότητες:
#   • Μη αρνητικό εξ ορισμού (όλοι οι παράγοντες ∈ [0,1]).
#   • Μονοτονικό ως προς την έκθεση του author στο project (όσο περισσότερα
#     αρχεία με δικό του KU, τόσο μεγαλύτερο).
#   • Ορισμένο σε ένα-μόνο-author σενάρια, όπου το προηγούμενο Δ δεν ήταν.
#   • COUNT(DISTINCT filename) → δεν μετράμε διπλά τα ίδια αρχεία σε
#     διαφορετικά commits.
# ═════════════════════════════════════════════════════════════════════════

def calculate_impact_at_loss(organization=None, repo_name=None):
    """
    Υπολογίζει το Impact@Loss ανά employee ΜΟΝΟ για legacy KUs
    (ku_source='legacy'). Για το Detector17 δες
    data_db_detector17.calculate_impact_at_loss_detector17().

    Returns:
        [
          {"employee_name": str,
           "impact_at_loss": float,     # ∈ [0, 1]
           "ku_count": int},
          ...
        ]
        Ταξινομημένο κατά impact_at_loss φθίνοντα.

    Σε περίπτωση σφάλματος DB, επιστρέφει {"error": str}.
    """
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # Common filters (ku_source='legacy' + optional org + optional repo)
        base_where = " WHERE ar.ku_source = 'legacy' "
        conditions = []
        params = []
        if organization:
            conditions.append("r.organization = %s")
            params.append(organization)
        if repo_name:
            conditions.append("ar.repo_name = %s")
            params.append(repo_name)
        where_extra = (" AND " + " AND ".join(conditions)) if conditions else ""

        # 1) total distinct files στο scope — denominator του IMPACT
        count_query = (
            "SELECT COUNT(DISTINCT ar.filename) "
            "FROM analysis_results ar "
            "JOIN repositories r ON ar.repo_name = r.name "
            + base_where + where_extra
        )
        cur.execute(count_query, tuple(params))
        row = cur.fetchone()
        total_files = int(row[0]) if row and row[0] else 0

        # 2) raw rows για να χτίσουμε KU_total[i] και KU_mine[i, author]
        select_query = (
            "SELECT ar.filename, ar.author, ar.detected_kus "
            "FROM analysis_results ar "
            "JOIN repositories r ON ar.repo_name = r.name "
            + base_where + where_extra
        )
        cur.execute(select_query, tuple(params))
        rows = cur.fetchall()

        cur.close()
        conn.close()
        conn = None

        if total_files == 0 or not rows:
            return []

        # KU_total[i]: μοναδικά filenames όπου KU[i]=1 (σε ολόκληρο το scope)
        ku_files_total = defaultdict(set)
        # KU_mine[author][i]: μοναδικά filenames του author όπου KU[i]=1
        author_ku_files = defaultdict(lambda: defaultdict(set))

        for filename, author, detected_kus in rows:
            # JSONB → ήδη dict από το psycopg2· αν όμως είναι str, parse το
            if isinstance(detected_kus, str):
                try:
                    detected_kus = json.loads(detected_kus)
                except Exception:
                    continue
            if not detected_kus:
                continue
            for ku, is_present in detected_kus.items():
                try:
                    if int(is_present) == 1:
                        ku_files_total[ku].add(filename)
                        author_ku_files[author][ku].add(filename)
                except (TypeError, ValueError):
                    continue

        results = []
        for author, kus in author_ku_files.items():
            per_ku_scores = []
            for ku, mine_filenames in kus.items():
                ku_total = len(ku_files_total.get(ku, ()))
                if ku_total == 0:
                    continue
                mine = len(mine_filenames)
                my_importance = mine / ku_total          # ∈ (0, 1]
                impact = ku_total / total_files          # ∈ (0, 1]
                per_ku_scores.append(my_importance * impact)

            if per_ku_scores:
                impact_at_loss = sum(per_ku_scores) / len(per_ku_scores)
            else:
                impact_at_loss = 0.0

            results.append({
                "employee_name": author,
                "impact_at_loss": impact_at_loss,
                "ku_count": len(per_ku_scores),
            })

        results.sort(key=lambda x: x["impact_at_loss"], reverse=True)
        return results

    except Exception as e:
        logging.exception("calculate_impact_at_loss failed")
        return {"error": str(e)}
    finally:
        if conn is not None:
            conn.close()