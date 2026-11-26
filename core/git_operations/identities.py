"""
Contributor identity deduplication.

Ο ίδιος developer εμφανίζεται συχνά με πολλά (όνομα, email) ζεύγη στο git
history, π.χ. "Andrea Zoitl <andrea.f.zoitl@gmail.com>", "Andrea F. Zoitl
<andrea.f.zoitl@gmail.com>" και "Andrea Zoitl <andrea.zoitl@gmx.at>".

Κανόνας (union-find): δύο identities ενώνονται αν έχουν
  • το ΙΔΙΟ email (case-insensitive), ή
  • το ΙΔΙΟ όνομα (case-insensitive, κανονικοποιημένα κενά).
Επιπλέον, αν το repo έχει .mailmap, το raw identity ενώνεται με το
mailmapped (%an/%ae ↔ %aN/%aE).

Δεν ενώνονται άτομα με διαφορετικό όνομα ΚΑΙ διαφορετικό email
(π.χ. "U <ulziij@outlook.com>" vs "Ulzii Jargalsaikhan <ulziij.work@gmail.com>").

Γενικά/placeholder ονόματα και emails (root, unknown, noreply@github.com, ...)
ΔΕΝ χρησιμοποιούνται ως κλειδί ένωσης — αλλιώς θα ένωναν άσχετους ανθρώπους.

Canonical identity κάθε ομάδας: το πιο «πραγματικό» όνομα (Όνομα Επώνυμο) και το
email με τα περισσότερα commits (με προτίμηση σε μη-noreply).
"""

import logging
import re
import subprocess
from collections import Counter, defaultdict

_GENERIC_NAMES = {
    "", "unknown", "root", "admin", "administrator", "user", "ubuntu", "github",
    "github action", "github actions", "github-actions", "github-actions[bot]",
    "dependabot", "dependabot[bot]", "renovate[bot]", "jenkins", "build", "bot",
    "your name", "eclipse webmaster", "genie", "none",
}
_GENERIC_EMAIL_PATTERNS = [
    re.compile(r"^noreply@github\.com$"),
    re.compile(r"^(no-?reply|noreply|donotreply)@"),
    re.compile(r"@(example\.(com|org)|localhost|localdomain|users\.noreply\.github\.com\.invalid)$"),
    re.compile(r"^(root|admin|user|unknown|git|build|jenkins)@"),
    re.compile(r"\[bot\]@"),
]


def _norm_name(name):
    return re.sub(r"\s+", " ", (name or "").strip()).casefold()


def _norm_email(email):
    return (email or "").strip().casefold()


def _usable_name(n):
    return bool(n) and n not in _GENERIC_NAMES


def _usable_email(e):
    return bool(e) and "@" in e and not any(p.search(e) for p in _GENERIC_EMAIL_PATTERNS)


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


class IdentityMap:
    """Αντιστοιχίζει (όνομα, email) ενός commit στο canonical identity."""

    def __init__(self, canonical_by_key, clusters):
        self._canon = canonical_by_key   # key -> (name, email)
        self.clusters = clusters         # canonical (name, email) -> [(name, email, commits), ...]

    def canonical(self, name=None, email=None):
        e, n = _norm_email(email), _norm_name(name)
        if e and ("e", e) in self._canon:
            return self._canon[("e", e)]
        if n and ("n", n) in self._canon:
            return self._canon[("n", n)]
        return (name or "", email or "")

    def canonical_email(self, name=None, email=None):
        """Για το Detector17 pipeline (author = email)."""
        cn, ce = self.canonical(name, email)
        return ce or cn or email or name or "unknown"

    def canonical_name(self, name=None, email=None):
        """Για το legacy pipeline (author = όνομα)."""
        cn, ce = self.canonical(name, email)
        return cn or name or ce or "unknown"

    def merged_groups(self):
        """Μόνο οι ομάδες που ενοποίησαν >1 identity (για logging/έλεγχο)."""
        return {k: v for k, v in self.clusters.items() if len(v) > 1}


def _pick_name(members, counts):
    """Προτίμηση σε «πραγματικό» όνομα: με κενό (Όνομα Επώνυμο), χωρίς \\ ή @,
    και μετά με τα περισσότερα commits. Π.χ. 'Antonio Garmendia' αντί για
    'LAPTOP-B5F9U8D1\\Antonio', 'Patrick Aigner' αντί για 'pazi146'."""
    by_name = Counter()
    for m in members:
        by_name[m[0]] += counts.get(m, 0)
    def score(n):
        looks_real = (" " in n.strip()) and ("\\" not in n) and ("@" not in n)
        return (looks_real, by_name[n], n)
    return max(by_name, key=score)


def _pick_email(members, counts):
    """Το email με τα περισσότερα commits, με προτίμηση σε μη-noreply."""
    by_email = Counter()
    for m in members:
        by_email[m[1]] += counts.get(m, 0)
    def score(e):
        return ("noreply" not in e.lower(), _usable_email(_norm_email(e)), by_email[e], e)
    return max(by_email, key=score)


def build_identity_map(repo_path, rev="HEAD"):
    """
    Διαβάζει όλο το history (ίδια πληροφορία με `git shortlog -se`) και
    επιστρέφει IdentityMap. Σε σφάλμα επιστρέφει κενό map (χωρίς ενοποίηση),
    ώστε η ανάλυση να μη σταματά ποτέ εξαιτίας του dedup.
    """
    try:
        out = subprocess.run(
            ["git", "-C", repo_path, "log", rev, "--format=%an%x00%ae%x00%aN%x00%aE"],
            capture_output=True, text=True, timeout=300, check=True,
        ).stdout
    except Exception as e:
        logging.warning(f"[identities] git log failed for {repo_path}: {e} — no dedup")
        return IdentityMap({}, {})

    counts = Counter()
    pairs = set()
    for line in out.splitlines():
        parts = line.split("\x00")
        if len(parts) != 4:
            continue
        raw, mapped = (parts[0], parts[1]), (parts[2], parts[3])
        counts[mapped] += 1
        pairs.add((raw, mapped))

    uf = _UF()
    idents = set()
    for raw, mapped in pairs:
        for ident in (raw, mapped):
            idents.add(ident)
            node = ("i",) + ident
            n, e = _norm_name(ident[0]), _norm_email(ident[1])
            uf.find(node)
            if _usable_email(e):
                uf.union(node, ("e", e))
            if _usable_name(n):
                uf.union(node, ("n", n))
        uf.union(("i",) + raw, ("i",) + mapped)     # .mailmap

    groups = defaultdict(list)
    for ident in idents:
        groups[uf.find(("i",) + ident)].append(ident)

    canonical_by_key, clusters = {}, {}
    for members in groups.values():
        canon = (_pick_name(members, counts), _pick_email(members, counts))
        clusters[canon] = sorted(
            {(m[0], m[1], counts.get(m, 0)) for m in members}, key=lambda x: -x[2])
        for name, email in members:
            e, n = _norm_email(email), _norm_name(name)
            if _usable_email(e):
                canonical_by_key[("e", e)] = canon
            if _usable_name(n):
                canonical_by_key[("n", n)] = canon

    imap = IdentityMap(canonical_by_key, clusters)
    merged = imap.merged_groups()
    logging.info(f"[identities] {repo_path}: {len(idents)} identities → "
                 f"{len(groups)} people ({len(merged)} merged groups)")
    return imap
