"""
KU taxonomy for the KU-Detector model (Elisavet's extension), now 31 KUs (v9):
the 17 original Detector17 KUs + 13 KUs from the BaSyx / Kura / VOStack
surveys + GEF_Classic from the Eclipse 4diac interview.

The ORDER of DETECTOR17_KU_IDS must match the output order of the trained
model (KU_IDS in the training notebook) — do not reorder.

These coexist with the legacy K1-K28 taxonomy. In the DB they are stored
with ku_source='detector17' so the two sets never collide.
"""

DETECTOR17_KU_IDS = [
    # ── 17 original Detector17 KUs ──
    "MQTT",
    "REST_APIs",
    "Concurrency",
    "WebSockets",
    "Messaging_APIs",
    "OPC_UA",
    "Telemetry_Data",
    "Edge_Computing",
    "OTA_Updates",
    "IoT_Security",
    "EMF",
    "Xtext",
    "Eclipse_RCP",
    "Embedded_RTOS",
    "Matter_Thread",
    "IEC_61499",
    "CMake",
    # ── 13 KUs from the BaSyx / Kura / VOStack surveys ──
    "Digital_Twin_Modelling",
    "Asset_Administration_Shell",
    "Semantic_Interoperability",
    "OSGi",
    "CoAP_LwM2M",
    "W3C_WoT",
    "Containerization",
    "Orchestration",
    "BPMN_Workflow",
    "TinyML_Edge_AI",
    "Spring_Framework",
    "Identity_Management",
    "Frontend_UI_GWT",
    # ── from the Eclipse 4diac interview ──
    "GEF_Classic",
]

NUM_DETECTOR17_KUS = len(DETECTOR17_KU_IDS)   # 31
DETECTOR17_KU_INDEX = {k: i for i, k in enumerate(DETECTOR17_KU_IDS)}

# File extensions this model is trained on (same as the training notebook)
DETECTOR17_FILE_TYPES = {
    ".java", ".kt",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx",
    ".py", ".dts", ".dtsi",
    ".cmake", ".xtext", ".ecore",
    ".xml", ".properties",
    ".fbt", ".sys",
    ".yaml", ".yml", ".json", ".jsonld",
    ".ttl", ".owl", ".rdf",
    ".bpmn", ".bpmn2",
    ".ts", ".js",
    ".bnd", ".dockerfile",
}
DETECTOR17_FILE_NAMES = {
    "CMakeLists.txt", "plugin.xml", "MANIFEST.MF",
    "feature.xml", "FreeRTOSConfig.h",
    "Dockerfile", "Containerfile",
}


# ─────────────────────────────────────────────────────────────────────────
# Deterministic import evidence (hybrid detection)
# A KU is also set when the file imports one of these EXTERNAL libraries
# anywhere in the file. The model only sees the first ~512 tokens of a file;
# these rules cover imports further down. Only library-specific packages —
# no project-internal or generic packages (e.g. NOT "org.eclipse.fordiac",
# "java.util.concurrent" or "org.eclipse.core.runtime").
# Rules for KUs that are not in DETECTOR17_KU_IDS are ignored.
# ─────────────────────────────────────────────────────────────────────────
DETECTOR17_IMPORT_RULES = {
    "MQTT": ["org.eclipse.paho.client.mqttv3", "org.eclipse.paho.mqttv5", "com.hivemq.client.mqtt", "io.vertx.mqtt"],
    "REST_APIs": ["org.springframework.web.bind.annotation", "org.springframework.web.client", "jakarta.ws.rs", "javax.ws.rs", "retrofit2"],
    "WebSockets": ["jakarta.websocket", "javax.websocket", "org.springframework.web.socket", "org.eclipse.jetty.websocket"],
    "Messaging_APIs": ["javax.jms", "jakarta.jms", "org.springframework.jms", "org.springframework.amqp", "com.rabbitmq.client", "org.apache.kafka", "org.apache.activemq"],
    "OPC_UA": ["org.eclipse.milo", "com.prosysopc.ua", "org.opcfoundation.ua", "open62541", "asyncua", "import opcua", "from opcua"],
    "Telemetry_Data": ["com.influxdb", "org.influxdb", "io.micrometer", "io.prometheus"],
    "Edge_Computing": ["org.eclipse.kura"],
    "OTA_Updates": ["org.eclipse.hawkbit"],
    "EMF": ["org.eclipse.emf.ecore", "org.eclipse.emf.common", "org.eclipse.emf.edit", "org.eclipse.emf.transaction"],
    "Xtext": ["org.eclipse.xtext"],
    "Eclipse_RCP": ["org.eclipse.ui.", "org.eclipse.swt.", "org.eclipse.jface."],
    "Embedded_RTOS": ["FreeRTOS.h", "<zephyr/", "\"mbed.h\"", "\"esp_", "\"stm32"],
    "Matter_Thread": ["openthread/", "CHIPDeviceLayer.h"],
    "IEC_61499": ["org.eclipse.fordiac.ide.model.libraryElement", "#include \"forte_"],
    "Digital_Twin_Modelling": ["com.azure.digitaltwins", "org.eclipse.ditto.things", "org.eclipse.ditto.client", "org.eclipse.basyx"],
    "Asset_Administration_Shell": ["org.eclipse.digitaltwin.aas4j", "org.eclipse.digitaltwin.basyx", "org.eclipse.basyx.aas", "org.eclipse.basyx.submodel", "de.fraunhofer.iosb.ilt.faaast", "aas_core3", "basyx.aas"],
    "Semantic_Interoperability": ["org.eclipse.rdf4j", "org.apache.jena", "com.github.jsonldjava", "com.apicatalog.jsonld", "org.semanticweb.owlapi", "rdflib", "pyld"],
    "OSGi": ["org.osgi.framework", "org.osgi.service", "org.apache.felix", "org.eclipse.equinox", "org.eclipse.osgi"],
    "CoAP_LwM2M": ["org.eclipse.californium.core", "org.eclipse.californium.elements", "org.eclipse.leshan", "liblwm2m", "aiocoap"],
    "W3C_WoT": ["@node-wot/", "wotpy", "org.eclipse.thingweb", "@thingweb/"],
    "Containerization": ["org.testcontainers", "com.github.dockerjava", "com.spotify.docker"],
    "Orchestration": ["io.fabric8.kubernetes", "io.fabric8.openshift", "io.kubernetes.client"],
    "BPMN_Workflow": ["org.camunda.bpm", "io.camunda.zeebe", "org.flowable", "org.activiti", "org.jbpm", "SpiffWorkflow"],
    "TinyML_Edge_AI": ["tensorflow/lite/micro", "edge-impulse-sdk", "tflite_runtime", "ai_edge_litert"],
    "Spring_Framework": ["org.springframework."],
    "Identity_Management": ["org.keycloak", "com.nimbusds.jose", "com.nimbusds.oauth2", "com.nimbusds.openid", "io.jsonwebtoken", "org.springframework.security.oauth2"],
    "Frontend_UI_GWT": ["com.google.gwt", "org.gwtproject", "com.google.web.bindery"],
    "GEF_Classic": ["org.eclipse.gef.", "org.eclipse.draw2d.", "org.eclipse.zest."],
}