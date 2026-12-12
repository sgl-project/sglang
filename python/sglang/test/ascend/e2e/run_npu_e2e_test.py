import argparse
import ast
import json
import logging
import os
import random
import re
import string
import subprocess
import time
import uuid
from pathlib import Path

import psutil
import yaml
from jinja2 import Template
from kubernetes import client, config
from kubernetes.client.rest import ApiException

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

KUBE_CONFIG = os.environ.get("KUBECONFIG")
logger.info(f"KUBE_CONFIG: {KUBE_CONFIG}")
config.load_kube_config(KUBE_CONFIG)
core_api = client.CoreV1Api()
custom_api = client.CustomObjectsApi()
batch_api = client.BatchV1Api()
rbac_api = client.RbacAuthorizationV1Api()

LOCAL_TIMEOUT = 12600

# A container that keeps crashing otherwise stays in CrashLoopBackOff until the
# workflow step timeout: restartPolicy=OnFailure has no restart cap, and Volcano
# cannot see the failure while the pod phase stays Running. Abort once a
# container has restarted this many times and dump its previous logs instead.
MAX_POD_RESTARTS = int(os.environ.get("NPU_E2E_MAX_POD_RESTARTS", "2"))


def _dump_previous_container_logs(namespace, pod_name, container_name, tail_lines=200):
    """Print the tail of the crashed (previous) container instance."""
    try:
        logs = core_api.read_namespaced_pod_log(
            name=pod_name,
            namespace=namespace,
            container=container_name,
            previous=True,
            tail_lines=tail_lines,
        )
    except ApiException as exc:
        logger.error(
            f"Could not read previous logs for {pod_name}/{container_name}: {exc}"
        )
        return
    logger.error(
        f"----- previous container logs: {pod_name}/{container_name} "
        f"(last {tail_lines} lines) -----"
    )
    for line in (logs or "").splitlines():
        logger.error(line)
    logger.error("----- end previous container logs -----")


def find_restart_looping_containers(pods, pod_name_key_str, max_restarts=None):
    """Return (pod, container, restart_count) for containers that restarted too often."""
    if max_restarts is None:
        max_restarts = MAX_POD_RESTARTS
    offenders = []
    for pod in pods.items:
        pod_name = pod.metadata.name
        if pod_name_key_str not in pod_name:
            continue
        status = pod.status
        if status is None:
            continue
        container_statuses = list(status.container_statuses or []) + list(
            status.init_container_statuses or []
        )
        for container_status in container_statuses:
            if container_status.restart_count >= max_restarts:
                offenders.append(
                    (pod_name, container_status.name, container_status.restart_count)
                )
    return offenders


script_path = os.path.dirname(os.path.abspath(__file__))

KUBE_JOB_SINGLE = "single"
KUBE_JOB_MULTI_PD_MIX = "multi-pd-mix"
KUBE_JOB_MULTI_PD_SEPARATION = "multi-pd-separation"
KUBE_JOB_MULTI_PD_MIX_GREEN = "multi-pd-mix-green"
KUBE_JOB_MULTI_PD_SEPARATION_GREEN = "multi-pd-separation-green"
KUBE_YAML_TEMPLATE = {
    KUBE_JOB_SINGLE: f"{script_path}/k8s_single.yaml.jinja2",
    KUBE_JOB_MULTI_PD_MIX: f"{script_path}/k8s_multi_pd_mix.yaml.jinja2",
    KUBE_JOB_MULTI_PD_MIX_GREEN: f"{script_path}/k8s_multi_pd_mix_green.yaml.jinja2",
    KUBE_JOB_MULTI_PD_SEPARATION: f"{script_path}/k8s_multi_pd_separation.yaml.jinja2",
    KUBE_JOB_MULTI_PD_SEPARATION_GREEN: f"{script_path}/k8s_multi_pd_separation_green.yaml.jinja2",
}

# A test case may declare its multi-node topology as a module-level mapping::
#
#     NPU_TEST_RESOURCE_INFO = {
#         "prefill_decode_deployment": "separation",
#         "prefill_size": 1,
#         "decode_size": 1,
#         "router_size": 1,
#     }
#
# The runner image has no NPU/torch stack, so the case module cannot be
# imported; the mapping is read with ast.literal_eval instead. Values given on
# the command line still win, so a workflow can override the case for a run.
TEST_RESOURCE_INFO_NAME = "NPU_TEST_RESOURCE_INFO"
DEPLOYMENT_TO_KUBE_JOB_TYPE = {
    "separation": KUBE_JOB_MULTI_PD_SEPARATION,
    "mix": KUBE_JOB_MULTI_PD_MIX,
}


def _find_repo_root():
    """Return the checkout root that contains test/registered, if any."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "test" / "registered").is_dir():
            return parent
    return None


def load_test_case_resource_info(test_case: str) -> dict:
    """Read ``NPU_TEST_RESOURCE_INFO`` from the test case file.

    Only plain literals are accepted (``ast.literal_eval``), so nothing in the
    case executes here. Returns an empty dict when the case does not declare
    the mapping, which keeps the existing command-line-driven callers working.
    """
    case_path = Path(test_case)
    if not case_path.is_absolute():
        repo_root = _find_repo_root()
        if repo_root is None:
            return {}
        case_path = repo_root / case_path
    if not case_path.is_file():
        return {}

    tree = ast.parse(case_path.read_text(encoding="utf-8"), filename=str(case_path))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if not any(
            isinstance(target, ast.Name) and target.id == TEST_RESOURCE_INFO_NAME
            for target in targets
        ):
            continue
        try:
            resource_info = ast.literal_eval(node.value)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{TEST_RESOURCE_INFO_NAME} in {case_path} must be a literal dict"
            ) from exc
        if not isinstance(resource_info, dict):
            raise ValueError(
                f"{TEST_RESOURCE_INFO_NAME} in {case_path} must be a dict, "
                f"got {type(resource_info).__name__}"
            )
        return resource_info
    return {}


def get_unique_random_string(length: int = 16, add_random: bool = True) -> str:
    """Generate a random string."""
    uuid_str = str(uuid.uuid4()).replace("-", "")

    if add_random:
        if length < 8:
            raise ValueError("length can not be smaller than 8")
        random_length = length - 8
        char_pool = string.ascii_lowercase + string.digits
        random_chars = "".join([random.choice(char_pool) for _ in range(random_length)])
        result = uuid_str[:8] + random_chars
    else:
        result = uuid_str[:length]

    return result


def create_kube_yaml(kube_yaml_template, output_yaml, pod_context):
    """Create a k8s config yaml file"""
    with open(kube_yaml_template, "r") as f:
        template = Template(f.read())
    kube_pod_yaml = template.render(pod_context)
    with open(output_yaml, "w") as f:
        f.write(kube_pod_yaml)
    logger.info(f"Pod YAML written to {output_yaml}")


def create_pod(yaml_file, namespace):
    """Create a pod by k8s config yaml file"""
    with open(yaml_file, "r", encoding="utf-8") as f:
        yaml_docs = list(yaml.safe_load_all(f))

    for doc in yaml_docs:
        if not doc:
            continue

        kind = doc.get("kind")
        api_version = doc.get("apiVersion")

        try:
            if kind == "Pod" and api_version == "v1":
                core_api.create_namespaced_pod(namespace=namespace, body=doc)
                logger.info(f"Pod {doc['metadata']['name']} created")

            elif kind == "Job" and api_version == "batch/v1":
                batch_api.create_namespaced_job(namespace=namespace, body=doc)
                logger.info(f"Job {doc['metadata']['name']} is created")

            elif kind == "Job" and api_version == "batch.volcano.sh/v1alpha1":
                response = custom_api.create_namespaced_custom_object(
                    group="batch.volcano.sh",
                    version="v1alpha1",
                    namespace=namespace,
                    plural="jobs",
                    body=doc,
                )
                logger.info(f"Volcano job {doc['metadata']['name']} is created")
                logger.debug(response)

            elif kind == "ConfigMap" and api_version == "v1":
                core_api.create_namespaced_config_map(namespace=namespace, body=doc)
                logger.info(f"ConfigMap {doc['metadata']['name']} is created")

            elif kind == "Role" and api_version == "rbac.authorization.k8s.io/v1":
                rbac_api.create_namespaced_role(namespace=namespace, body=doc)
                logger.info(f"Role {doc['metadata']['name']} is created")

            elif (
                kind == "RoleBinding" and api_version == "rbac.authorization.k8s.io/v1"
            ):
                rbac_api.create_namespaced_role_binding(namespace=namespace, body=doc)
                logger.info(f"RoleBinding {doc['metadata']['name']} is created")

            elif kind == "Deployment" and api_version == "apps/v1":
                apps_api = client.AppsV1Api()
                apps_api.create_namespaced_deployment(namespace=namespace, body=doc)
                logger.info(f"Deployment {doc['metadata']['name']} is created")

            elif kind == "StatefulSet" and api_version == "apps/v1":
                apps_api = client.AppsV1Api()
                apps_api.create_namespaced_stateful_set(namespace=namespace, body=doc)
                logger.info(f"StatefulSet {doc['metadata']['name']} is created")

            elif kind == "Service" and api_version == "v1":
                core_api.create_namespaced_service(namespace=namespace, body=doc)
                logger.info(f"Service {doc['metadata']['name']} is created")

            else:
                raise f"Unrecognized kind: {kind}/{api_version}"
        except ApiException as e:
            print(f"create resource {kind} error: {e}")
            raise


def delete_pod(yaml_file, namespace):
    """Delete k8s pod by config yaml file"""
    with open(yaml_file, "r", encoding="utf-8") as f:
        yaml_docs = list(yaml.safe_load_all(f))
    for doc in yaml_docs:
        if not doc:
            continue

        kind = doc.get("kind")
        api_version = doc.get("apiVersion")
        try:
            if kind == "Job" and api_version == "batch.volcano.sh/v1alpha1":
                job_name = doc["metadata"]["name"]
                response = custom_api.delete_namespaced_custom_object(
                    group="batch.volcano.sh",
                    version="v1alpha1",
                    namespace=namespace,
                    plural="jobs",
                    name=job_name,
                    body=client.V1DeleteOptions(
                        grace_period_seconds=0, propagation_policy="Foreground"
                    ),
                )
                logger.info(f"Deleted job {job_name}")
                logger.info(f"Response status: {response.get('status')}")
            elif kind == "ConfigMap" and api_version == "v1":
                config_map_name = doc["metadata"]["name"]
                core_api.delete_namespaced_config_map(
                    name=config_map_name, namespace=namespace
                )
                print(f"ConfigMap {config_map_name} is deleted.")
            elif kind == "Deployment" and api_version == "apps/v1":
                deployment_name = doc["metadata"]["name"]
                apps_api = client.AppsV1Api()
                apps_api.delete_namespaced_deployment(
                    name=deployment_name,
                    namespace=namespace,
                    body=client.V1DeleteOptions(
                        grace_period_seconds=0, propagation_policy="Foreground"
                    ),
                )
                logger.info(f"Deployment {deployment_name} is deleted.")

            elif kind == "StatefulSet" and api_version == "apps/v1":
                statefulset_name = doc["metadata"]["name"]
                apps_api = client.AppsV1Api()
                apps_api.delete_namespaced_stateful_set(
                    name=statefulset_name,
                    namespace=namespace,
                    body=client.V1DeleteOptions(
                        grace_period_seconds=0, propagation_policy="Foreground"
                    ),
                )
                logger.info(f"StatefulSet {statefulset_name} is deleted.")

            elif kind == "Service" and api_version == "v1":
                service_name = doc["metadata"]["name"]
                core_api.delete_namespaced_service(
                    name=service_name,
                    namespace=namespace,
                    body=client.V1DeleteOptions(
                        grace_period_seconds=0, propagation_policy="Foreground"
                    ),
                )
                logger.info(f"Service {service_name} is deleted.")

            else:
                raise f"Unrecognized kind: {kind}/{api_version}"
        except ApiException as e:
            raise f"delete resource {kind} error: {e}"


def check_parent_process():
    """Check parent process is alive or not."""
    try:
        parent_pid = os.getppid()
        psutil.Process(parent_pid)
        return True
    except psutil.NoSuchProcess:
        return False


def check_pods_ready(namespace, pod_name_key_str, timeout=300):
    """Waiting for all k8s pods are ready"""
    logger.info("Waiting all pods to running...")
    start_time = time.time()

    while time.time() - start_time < timeout:
        if not check_parent_process():
            raise Exception("Parent process exited.")

        pods = core_api.list_namespaced_pod(namespace=namespace)

        if len(pods.items) == 0:
            time.sleep(5)
            continue

        offenders = find_restart_looping_containers(pods, pod_name_key_str)
        if offenders:
            details = []
            for pod_name, container_name, restart_count in offenders:
                details.append(f"{pod_name}/{container_name}={restart_count}")
                logger.error(
                    f"Pod {pod_name} container {container_name} has restarted "
                    f"{restart_count} times (limit {MAX_POD_RESTARTS}); its "
                    "process keeps crashing."
                )
                _dump_previous_container_logs(namespace, pod_name, container_name)
            raise RuntimeError(
                "Pods are crash-looping before the test starts "
                f"({', '.join(details)}); aborting instead of waiting for the "
                f"{timeout}s timeout. See the previous container logs above."
            )

        all_running = True
        sglang_pods_found = False
        for pod in pods.items:
            pod_name = pod.metadata.name
            if pod_name_key_str not in pod_name:
                continue

            sglang_pods_found = True
            status = pod.status
            phase = status.phase
            logger.info(f"Pod: {pod_name}, status: {phase}")
            if phase in ("Succeeded", "Failed"):
                raise RuntimeError(
                    f"Pod {pod_name} entered terminal state {phase!r} before "
                    "becoming Ready; this usually means the container exited "
                    "early (import error, crash, missing binary, ...). Check "
                    "the pod logs above for the root cause."
                )
            if phase != "Running":
                all_running = False
                break

            containers_ready = True
            for condition in status.conditions:
                if condition.type == "Ready" and condition.status != "True":
                    containers_ready = False
                    break

            if not containers_ready:
                all_running = False
                break

        if not sglang_pods_found:
            logger.info("No sglang pod, waiting...")
            time.sleep(5)
            continue
        if all_running:
            logger.info("All sglang Pod is Running !")
            return True

        time.sleep(5)

    logger.info(f"timeout in {timeout}s")
    return False


def create_or_update_configmap(cm_name: str, data: dict, namespace: str):
    """Create a k8s configmap or update it if already exists"""
    cm_metadata = client.V1ObjectMeta(name=cm_name, namespace=namespace)
    configmap = client.V1ConfigMap(
        api_version="v1", kind="ConfigMap", metadata=cm_metadata, data=data
    )

    try:
        response = core_api.create_namespaced_config_map(
            namespace=namespace, body=configmap
        )
        logger.info(f"ConfigMap '{cm_name}' create successfully!")
        logger.info(f"data: {list(data.keys())}")
        return response
    except ApiException as e:
        if e.status == 409:
            logger.info(f"ConfigMap {cm_name} already exists. Updating...")
            response = core_api.replace_namespaced_config_map(
                namespace=namespace, name=cm_name, body=configmap
            )
            logger.info(f"ConfigMap {cm_name} updated successfully.")
            return response
        else:
            error_msg = f"ConfigMap create failed: {e.reason}"
            if e.body:
                error_msg += f" | details: {e.body}"
            logger.info(error_msg)
            raise


def prepare_cm_data(namespace, pod_string, run_id=None):
    """Prepare a configmap data: {pod_name: pod_ip} by the running pod's information.

    When run_id is provided, the label selector is scoped to that run_id so that
    concurrent runs in the same namespace do not pollute each other's ConfigMap.
    The pod_string filter (final_kube_job_name) still acts as a safety net.
    """
    if run_id:
        label_selector = f"app=sgl-ascend,run-id={run_id}"
    else:
        label_selector = "app=sgl-ascend"
    pods = core_api.list_namespaced_pod(
        namespace=namespace, label_selector=label_selector
    )
    data = {}
    for pod in pods.items:
        pod_name = pod.metadata.name
        if pod_string in pod_name:
            pod_ip = pod.status.pod_ip
            data[pod_name] = pod_ip
    return data


def monitor_pod_logs(
    kube_job_type,
    kube_job_prefix_name,
    namespace,
    timeout=LOCAL_TIMEOUT,
    streamed_metrics=None,
    streamed_labels=None,
):
    """Monitor the logs of the specified pod until the special pattern is matched or reaches its timeout.

    ``streamed_metrics`` and ``streamed_labels`` are updated in place while the
    log streams. Callers pass their own dicts so the metrics survive the
    "test result was FAILED" exception raised below and can still be written to
    metrics.json by the caller's finally block.
    """
    monitor_pod_name = {
        KUBE_JOB_SINGLE: f"{kube_job_prefix_name}-pod-0",
        KUBE_JOB_MULTI_PD_MIX: f"{kube_job_prefix_name}-sglang-node-0",
        KUBE_JOB_MULTI_PD_SEPARATION: f"{kube_job_prefix_name}-sgl-router-0",
    }
    pod_name = monitor_pod_name.get(kube_job_type)

    # Build kubectl command
    cmd = ["kubectl", "logs", "-f", "-n", namespace, pod_name]

    # Define multiline pattern to match
    pattern_lines = [
        r"^-{70,}$",
        r"^Ran \d+ tests? in [\d.]+s$",
        r"^$",
        r"^(OK|FAILED \(errors=\d+\))$",
    ]
    patterns = [re.compile(line_pattern) for line_pattern in pattern_lines]
    pattern_ok = re.compile(r"^OK$")

    # [METRIC] lines are printed by dump_metric while the test runs, i.e. before
    # the pod-side log is archived. Collect them from the stream so results do
    # not depend on the pod winning the race against delete_pod() below.
    if streamed_metrics is None:
        streamed_metrics = {}
    if streamed_labels is None:
        streamed_labels = {}
    # ``dump_metric`` may append a ``test=<class.method>`` field between the
    # value and the labels, so accept it explicitly; matching only
    # ``value labels=...`` silently dropped every metric emitted by tests.
    metric_pattern = re.compile(
        r"^\[METRIC\] (\S+)=(\S+)(?: test=\S+)?(?: labels=(.*))?$"
    )

    process = None
    try:
        # Start kubectl logs process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            bufsize=1,
        )

        logger.info(f"Starting to monitor logs for Pod: {pod_name}")
        match_state = 0
        is_success = False

        # Use two threads: one for reading logs, one for checking pod status
        import threading

        # Shared variables
        match_event = threading.Event()
        pod_error_event = threading.Event()
        reported_restarts = set()
        pod_error_detail = []

        def _error(message):
            if not pod_error_detail:
                return message
            return f"{message}: {'; '.join(pod_error_detail)}"

        def read_logs():
            """Thread function to read logs continuously"""
            nonlocal is_success, match_state

            while process.poll() is None and not match_event.is_set():
                line = process.stdout.readline()
                if line:
                    line = line.rstrip("\n")
                    print(line)
                    metric_match = metric_pattern.match(line)
                    if metric_match:
                        key, raw_value = metric_match.group(1), metric_match.group(2)
                        try:
                            raw_value = float(raw_value)
                        except ValueError:
                            pass
                        streamed_metrics[key] = raw_value
                        labels = _parse_metric_labels(metric_match.group(3))
                        if labels:
                            streamed_labels[key] = labels
                    # Check if current line matches expected pattern
                    if match_state < len(patterns) and patterns[match_state].match(
                        line
                    ):
                        match_state += 1
                        if match_state == len(patterns):
                            if pattern_ok.match(line):
                                is_success = True
                            logger.info("Detected complete test completion pattern!")
                            match_event.set()
                    else:
                        match_state = 0
                        if patterns[0].match(line):
                            match_state = 1

            # Read remaining output after process exits
            if not match_event.is_set():
                remaining_output, stderr_output = process.communicate()
                if remaining_output:
                    print(remaining_output)
                if stderr_output:
                    logger.error(f"kubectl command error: {stderr_output}")
                    pod_error_event.set()

        def check_pods_running(namespace, pod_name_key_str):
            """check pods are running and not crash-looping"""
            pods = core_api.list_namespaced_pod(namespace=namespace)
            if len(pods.items) == 0:
                logger.warning(f"No pods found in the namespace {namespace}")
                return False

            offenders = find_restart_looping_containers(pods, pod_name_key_str)
            for pod_name, container_name, restart_count in offenders:
                if (pod_name, container_name) in reported_restarts:
                    continue
                reported_restarts.add((pod_name, container_name))
                logger.error(
                    f"Pod {pod_name} container {container_name} restarted "
                    f"{restart_count} times (limit {MAX_POD_RESTARTS}); its "
                    "process keeps crashing."
                )
                _dump_previous_container_logs(namespace, pod_name, container_name)
                pod_error_detail.append(
                    f"{pod_name}/{container_name} restarted {restart_count} times"
                )
            if offenders:
                return False

            for pod in pods.items:
                pod_name = pod.metadata.name
                if pod_name_key_str not in pod_name:
                    continue
                # The DeepSWE amd64 eval pod is created by the router pod at
                # test time and is expected to be Pending while pulling images /
                # waiting for an amd64 node; it must not fail the volcano-job
                # liveness check here.
                if (pod.metadata.labels or {}).get("app") == "sgl-deepswe-eval":
                    continue
                status = pod.status
                phase = status.phase
                if phase != "Running":
                    logger.error(f"Pod {pod_name} is not running, status: {phase}")
                    pod_error_detail.append(f"{pod_name} is {phase}")
                    return False

            return True

        def check_pod_status():
            """Thread function to check pod status periodically"""
            start_time = time.time()
            while not match_event.is_set() and not pod_error_event.is_set():
                if time.time() - start_time > timeout:
                    pod_error_event.set()
                    break

                if not check_parent_process():
                    logger.error(f"Parent process exited. Exiting...")
                    pod_error_event.set()
                    break

                if not check_pods_running(
                    namespace=namespace, pod_name_key_str=kube_job_prefix_name
                ):
                    logger.error(
                        f"Some pods are not running properly. Please check the sglang logs on these pods. Exiting..."
                    )
                    pod_error_event.set()
                    break

                # Sleep for a short time before next check
                time.sleep(0.5)

        # Start threads
        log_thread = threading.Thread(target=read_logs)
        status_thread = threading.Thread(target=check_pod_status)

        log_thread.daemon = True
        status_thread.daemon = True

        log_thread.start()
        status_thread.start()

        # Wait for either match event or error event
        start_time = time.time()
        while not match_event.is_set() and not pod_error_event.is_set():
            if time.time() - start_time > timeout:
                raise Exception(
                    _error(f"Timeout exceeded, the thread is {timeout} seconds long.")
                )
            time.sleep(0.1)

        # Check if pattern was successfully matched
        if not match_event.is_set():
            if process.poll() is not None:
                remaining_output, stderr_output = process.communicate()
                if remaining_output:
                    logger.info(remaining_output)
                if stderr_output:
                    raise Exception(f"kubectl command error: {stderr_output}")
                else:
                    raise Exception(
                        _error("Pod logs ended but target pattern was not detected")
                    )
            else:
                raise Exception(
                    _error("Monitoring ended but target pattern was not detected")
                )
        elif not is_success:
            raise Exception("The test result was FAILED!")
        else:
            logger.info("The test result was OK!")
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    return streamed_metrics, streamed_labels


def _parse_metric_labels(raw):
    """Decode the `labels=` JSON that dump_metric appends; None when absent."""
    if not raw:
        return None
    try:
        labels = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return labels if isinstance(labels, dict) else None


def generate_metrics_json(
    metrics_data_file, test_case, status, streamed_metrics=None, streamed_labels=None
):
    """Collect [METRIC] lines and write metrics.json.

    This writes ${metrics_data_file}/metrics.json only, which feeds the
    persistence-directory output (e.g. /root/.cache/tests/output/...).
    It is NOT consumed by CI artifacts (the former /tmp/metrics.json +
    'Upload metrics' path was removed).

    The [METRIC] lines are parsed from the live pod log stream
    (``streamed_metrics``); each pod archives its own log under node_logs/ for
    the artifact, so there is no single shared log file to read back here.

    ``streamed_labels`` keeps each metric's dump_metric labels -- notably the
    evaluation ``dataset`` -- so consumers can tell gpqa_diamond from gsm8k
    instead of reading a bare ``accuracy`` number.
    """
    metrics = {}
    baselines = {}
    metric_labels = {}

    def _record_metric(key, value):
        if key.endswith("_baseline"):
            baselines[key[: -len("_baseline")]] = value
        else:
            metrics[key] = value

    for key, value in (streamed_metrics or {}).items():
        _record_metric(key, value)
    metric_labels.update(streamed_labels or {})
    # Baseline rows are folded into `baselines`; keep only metric labels.
    metric_labels = {
        name: labels
        for name, labels in metric_labels.items()
        if not name.endswith("_baseline")
    }

    tc_name = test_case.rsplit("/", 1)[-1].rsplit(".", 1)[0]

    test_type = "unknown"
    # nightly: .../output/{branch}-{date}-{run_id}-{run_attempt}/{workflow}/{test_type}/...
    # PR:      .../output/{test_type}/{date}/{tc_name}
    # After `output`, rest >= 4 segments -> test_type at parts[i+3]; otherwise at parts[i+1].
    parts = metrics_data_file.split("/")
    for i, part in enumerate(parts):
        if part == "output":
            rest = len(parts) - (i + 1)
            if rest >= 4:
                test_type = parts[i + 3]
            elif rest >= 1:
                test_type = parts[i + 1]
            break

    output = {
        "test_case": tc_name,
        "test_type": test_type,
        "status": status,
        "metrics": metrics,
        "baselines": baselines,
        "labels": metric_labels,
    }

    output_path = os.path.join(metrics_data_file, "metrics.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Metrics JSON written to {output_path}")


def dump_pod_logs(namespace, pod_name_key_str, metrics_data_file):
    """Archive the container log of every pod that has not archived its own.

    The pod-side script only copies its own log after its test process exits, so
    when one role fails the remaining pods are deleted before they archive
    anything (the prefill pod was the only log in the artifact). Running before
    delete_pod() captures the router, prefill and decode logs no matter how each
    pod ended; pods that already wrote their own copy under the same
    ${pod_name}.log are left untouched.
    """
    if not metrics_data_file:
        return
    try:
        pods = core_api.list_namespaced_pod(namespace=namespace)
    except Exception as e:
        logger.warning(f"Failed to list pods for log collection: {e}")
        return

    for pod in pods.items:
        pod_name = pod.metadata.name
        if pod_name_key_str not in pod_name:
            continue
        out_dir = os.path.join(metrics_data_file, "node_logs", pod_name)
        # The pod script archives its own stdout as <pod_name>.log once its test
        # process exits; skip it so the same pod is not stored twice.
        out_path = os.path.join(out_dir, f"{pod_name}.log")
        if os.path.isfile(out_path):
            logger.info(f"Pod log already archived by {pod_name}, skipping")
            continue
        # Only a complete snapshot may take the final name: the pod-side copy
        # and the workflow's fallback both skip when <pod_name>.log exists, so a
        # truncated file from a failed kubectl would hide the pod's own log.
        tmp_path = f"{out_path}.tmp"
        try:
            os.makedirs(out_dir, exist_ok=True)
            # Write straight to disk: a router/prefill log can be tens of MB.
            with open(tmp_path, "w", encoding="utf-8") as f:
                result = subprocess.run(
                    [
                        "kubectl",
                        "logs",
                        "-n",
                        namespace,
                        pod_name,
                        "--all-containers=true",
                    ],
                    stdout=f,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=120,
                )
            if result.returncode != 0:
                logger.warning(
                    f"kubectl logs {pod_name} failed: {result.stderr.strip()}"
                )
            else:
                os.replace(tmp_path, out_path)
                logger.info(f"Pod log saved to {out_path}")
        except Exception as e:
            logger.warning(f"Failed to archive logs for pod {pod_name}: {e}")
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def run_npu_e2e_test_case(
    docker_image_url: str,
    kube_name_space: str,
    kube_job_type: str,
    kube_job_name_prefix: str,
    resource_info: dict,
    sglang_source_relative_path: str,
    metrics_data_file: str,
    test_case: str,
    sglang_is_in_ci=False,
    env="debug",
    trouble_shotting=False,
    transformers_version="",
    run_id: str = "",
    container_patches: str = "",
    accuracy_dataset: str = "",
    use_image_sglang: str = "false",
    test_method: str = "",
):
    """The method for running a npu e2e test case.
    Args:
        docker_image_url (str): the url of docker image for creating k8s pods.
        kube_name_space (str): the namespace of the k8s.
        kube_job_name_prefix (str): the prefix of the k8s job name which will be set as the prefix of the pod name.
        resource_info (dict): the number of k8s nodes used by the testcase.
            for pd-separation as: {"prefill_size": 1, "decode_size": 1, "router_size": 1};
            for pd-mix as: {"node_size": 2; single: {"npu_size": 4}
        sglang_source_relative_path (str): the relative path of the sglang source on shared-disk.
        metrics_data_file (str): the output path of the metrics data file, only for performance testing.
        test_case (str): the test case relative path in sglang source root path. like test/registered/...
        sglang_is_in_ci (bool): whether running in CI environment.
        env (str): the environment to run the test on.  Choose one in ["debug", "ci"]
        run_id (str): the GitHub Actions run_id, used to label pods for run-scoped
            isolation when multiple runs share the same k8s namespace.
        accuracy_dataset (str): dataset name injected into multi-node pods as
            NPU_ACCURACY_DATASET (gsm8k on weekdays, gpqa_diamond on weekends).
        test_method (str): single unittest method ("Class.method") injected into
            pods as NPU_TEST_METHOD; empty runs every test in test_case.
    """
    random_str = get_unique_random_string(16, True)

    kube_config_map = f"sglang-configmap-{random_str}"
    final_kube_job_name = f"{kube_job_name_prefix}-{random_str}"
    # run_label is injected into the pod as RUN_LABEL to build the pod log directory prefix.
    # nightly (>=4 segments after `output`): first two segments {branch}-{date}-{run_id}-{run_attempt}/{workflow}
    # PR legacy layout: fall back to the date segment to keep the original {date}/{tc_name}/{host} path.
    parts = (
        metrics_data_file.split("/output/")[-1]
        if "/output/" in metrics_data_file
        else ""
    )
    if parts:
        segments = parts.split("/")
        if len(segments) >= 4:
            run_label = "/".join(segments[:2])
        else:
            run_label = segments[1] if len(segments) > 1 else "unknown"
    else:
        run_label = "unknown"

    kube_yaml_file_dict = {
        KUBE_JOB_SINGLE: f"k8s_single_{random_str}.yaml",
        KUBE_JOB_MULTI_PD_MIX: f"k8s_multi_pd_mix_{random_str}.yaml",
        KUBE_JOB_MULTI_PD_SEPARATION: f"k8s_multi_pd_separation_{random_str}.yaml",
    }
    kube_yaml_file = kube_yaml_file_dict.get(kube_job_type)

    try:
        logger.info(
            f"Apply k8s yaml... KUBE_NAME_SPACE:{kube_name_space}, KUBE_CONFIG_MAP:{kube_config_map}, "
            f"KUBE_JOB_TYPE:{kube_job_type}, KUBE_YAML_FILE:{kube_yaml_file}"
        )

        if kube_job_type == KUBE_JOB_SINGLE:
            k8s_context = {
                "image": docker_image_url,
                "name_space": kube_name_space,
                "kube_job_name": final_kube_job_name,
                "kube_config": KUBE_CONFIG,
                "npu_size": resource_info["npu_size"],
                "sglang_source_relative_path": sglang_source_relative_path,
                "metrics_data_file": metrics_data_file,
                "test_case": test_case,
                "sglang_is_in_ci": sglang_is_in_ci,
                "env": env,
                "trouble_shotting": trouble_shotting,
                "transformers_version": transformers_version,
                "run_label": run_label,
                "run_id": run_id,
                "use_image_sglang": use_image_sglang,
                "test_method": test_method,
                "container_patches": container_patches,
            }
            create_kube_yaml(
                kube_yaml_template=KUBE_YAML_TEMPLATE.get(kube_job_type),
                output_yaml=kube_yaml_file,
                pod_context=k8s_context,
            )
        elif kube_job_type == KUBE_JOB_MULTI_PD_MIX:
            k8s_context = {
                "image": docker_image_url,
                "name_space": kube_name_space,
                "kube_job_name": final_kube_job_name,
                "kube_config": KUBE_CONFIG,
                "kube_config_map": kube_config_map,
                "node_size": resource_info["node_size"],
                "sglang_source_relative_path": sglang_source_relative_path,
                "metrics_data_file": metrics_data_file,
                "test_case": test_case,
                "sglang_is_in_ci": sglang_is_in_ci,
                "env": env,
                "trouble_shotting": trouble_shotting,
                "transformers_version": transformers_version,
                "run_label": run_label,
                "run_id": run_id,
                "accuracy_dataset": accuracy_dataset,
                "use_image_sglang": use_image_sglang,
                "test_method": test_method,
                "container_patches": container_patches,
            }
            template_key = (
                KUBE_JOB_MULTI_PD_MIX_GREEN if env == "green" else kube_job_type
            )
            create_kube_yaml(
                kube_yaml_template=KUBE_YAML_TEMPLATE.get(template_key),
                output_yaml=kube_yaml_file,
                pod_context=k8s_context,
            )
        elif kube_job_type == KUBE_JOB_MULTI_PD_SEPARATION:
            k8s_context = {
                "image": docker_image_url,
                "name_space": kube_name_space,
                "kube_job_name": final_kube_job_name,
                "kube_config": KUBE_CONFIG,
                "kube_config_map": kube_config_map,
                "prefill_size": resource_info["prefill_size"],
                "decode_size": resource_info["decode_size"],
                "router_size": resource_info["router_size"],
                "container_patches": container_patches,
                "sglang_source_relative_path": sglang_source_relative_path,
                "metrics_data_file": metrics_data_file,
                "test_case": test_case,
                "sglang_is_in_ci": sglang_is_in_ci,
                "env": env,
                "trouble_shotting": trouble_shotting,
                "transformers_version": transformers_version,
                "run_label": run_label,
                "run_id": run_id,
                "accuracy_dataset": accuracy_dataset,
                "use_image_sglang": use_image_sglang,
                "test_method": test_method,
            }
            template_key = (
                KUBE_JOB_MULTI_PD_SEPARATION_GREEN if env == "green" else kube_job_type
            )
            create_kube_yaml(
                kube_yaml_template=KUBE_YAML_TEMPLATE.get(template_key),
                output_yaml=kube_yaml_file,
                pod_context=k8s_context,
            )
        else:
            raise Exception(f"Unknown k8s job type: {kube_job_type}")

        create_pod(yaml_file=kube_yaml_file, namespace=kube_name_space)

        if check_pods_ready(
            kube_name_space, final_kube_job_name, timeout=LOCAL_TIMEOUT
        ):
            if kube_job_type != "single":
                matching_pod_string = final_kube_job_name
                cm_data = prepare_cm_data(
                    kube_name_space, matching_pod_string, run_id=run_id
                )
                if not cm_data:
                    logger.info(
                        f"No sglang pod found while matching {matching_pod_string}"
                    )

                response = create_or_update_configmap(
                    cm_name=kube_config_map, data=cm_data, namespace=kube_name_space
                )
                logger.info(response)
        else:
            logger.info("Pod not ready, maybe not enough resource")

        monitor_success = False
        streamed_metrics = {}
        streamed_labels = {}
        try:
            monitor_pod_logs(
                kube_job_type,
                final_kube_job_name,
                kube_name_space,
                LOCAL_TIMEOUT,
                streamed_metrics,
                streamed_labels,
            )
            monitor_success = True
        except Exception:
            logger.error(f"Test case failed: {test_case}", exc_info=True)
            raise
        finally:
            if metrics_data_file:
                status = "pass" if monitor_success else "fail"
                try:
                    generate_metrics_json(
                        metrics_data_file,
                        test_case,
                        status,
                        streamed_metrics,
                        streamed_labels,
                    )
                except Exception as e:
                    logger.error(f"Failed to generate metrics JSON: {e}", exc_info=True)
    finally:
        dump_pod_logs(kube_name_space, final_kube_job_name, metrics_data_file)
        if os.path.exists(kube_yaml_file):
            # Don't delete pod when trouble_shotting is enabled
            if not trouble_shotting:
                delete_pod(yaml_file=kube_yaml_file, namespace=kube_name_space)
                os.remove(kube_yaml_file)
            else:
                logger.info(
                    f"Trouble shooting mode enabled, keeping pod {final_kube_job_name} alive"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Apply k8s yaml", formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Docker image to use",
    )

    parser.add_argument(
        "--prefill-size",
        type=int,
        required=False,
        default=None,
        help="Number of prefill nodes. Defaults to the test case's "
        f"{TEST_RESOURCE_INFO_NAME}, then 1.",
    )

    parser.add_argument(
        "--decode-size",
        type=int,
        required=False,
        default=None,
        help="Number of decode nodes. Defaults to the test case's "
        f"{TEST_RESOURCE_INFO_NAME}, then 1.",
    )

    parser.add_argument(
        "--router-size",
        type=int,
        required=False,
        default=None,
        help="Number of router nodes. Defaults to the test case's "
        f"{TEST_RESOURCE_INFO_NAME}, then 1.",
    )

    parser.add_argument(
        "--node-size",
        type=int,
        required=False,
        default=None,
        help="Number of nodes for multi-node-pd-mix scenario. Defaults to the "
        f"test case's {TEST_RESOURCE_INFO_NAME}, then 2.",
    )

    parser.add_argument(
        "--npu-size",
        type=int,
        required=False,
        default=0,
        help="Number of npu for single-node scenario",
    )

    parser.add_argument(
        "--sglang-source-relative-path",
        type=str,
        required=True,
        help="Sglang source code relative path on shared-disk(NFS_ROOT_PATH: /data/ascend-ci-share-pkking-sglang/)",
    )

    parser.add_argument(
        "--metrics-data-file",
        type=str,
        required=False,
        default="",
        help="Metrics data file",
    )

    parser.add_argument(
        "--test-case",
        type=str,
        required=True,
        help="Test case path",
    )

    parser.add_argument(
        "--sglang-is-in-ci",
        action="store_true",
        help="Used to set env var SGLANG_IS_IN_CI in pod",
    )

    parser.add_argument(
        "--kube-name-space",
        type=str,
        required=True,
        help="K8s name space",
    )

    parser.add_argument(
        "--kube-job-type",
        type=str,
        choices=[KUBE_JOB_SINGLE, KUBE_JOB_MULTI_PD_MIX, KUBE_JOB_MULTI_PD_SEPARATION],
        required=False,
        default="",
        help=f"K8s job type [{KUBE_JOB_SINGLE}, {KUBE_JOB_MULTI_PD_MIX}, {KUBE_JOB_MULTI_PD_SEPARATION}]. "
        f"Defaults to the test case's {TEST_RESOURCE_INFO_NAME}"
        "['prefill_decode_deployment'].",
    )

    parser.add_argument(
        "--kube-job-name-prefix",
        type=str,
        required=True,
        help="K8s job name prefix",
    )

    parser.add_argument(
        "--env",
        type=str,
        choices=["debug", "ci", "green"],
        required=True,
        help="Environment type",
    )

    parser.add_argument(
        "--trouble-shotting",
        action="store_true",
        help="Used for troubleshotting issues, such as retaining pods",
    )

    parser.add_argument(
        "--transformers-version",
        type=str,
        required=False,
        default="",
        help="The transformers version number for running sglang. Use default version in image if keep empty.",
    )

    parser.add_argument(
        "--run-id",
        type=str,
        required=False,
        default="",
        help="GitHub Actions run_id, used to label pods for run-scoped isolation.",
    )

    parser.add_argument(
        "--container-patches",
        type=str,
        required=False,
        default="",
        help="Comma separated directories (relative to the repo root) holding the "
        "container patch archives the workflow already extracted. Each pod runs "
        "the install.sh found in them before the test. Empty keeps the image "
        "untouched.",
    )

    parser.add_argument(
        "--accuracy-dataset",
        type=str,
        required=False,
        default="",
        help="Dataset injected into multi-node pods as NPU_ACCURACY_DATASET "
        "(gsm8k on weekdays, gpqa_diamond on weekends).",
    )

    parser.add_argument(
        "--use-image-sglang",
        type=str,
        required=False,
        default="false",
        help="If 'true', pods import sglang from the image's site-packages "
        "instead of the checkout mounted at /root/sglang/python. Test "
        "case scripts still come from the mounted source tree.",
    )

    parser.add_argument(
        "--test-method",
        type=str,
        required=False,
        default="",
        help="Single unittest method ('Class.method') to run inside the test "
        "case; empty runs every test in the file.",
    )

    args = parser.parse_args()

    docker_image_url = args.image
    npu_size = int(args.npu_size)
    sglang_source_relative_path = args.sglang_source_relative_path
    metrics_data_file = args.metrics_data_file
    test_case = args.test_case
    sglang_is_in_ci = args.sglang_is_in_ci
    env = args.env
    trouble_shotting = args.trouble_shotting
    transformers_version = args.transformers_version
    run_id = args.run_id
    container_patches = args.container_patches
    accuracy_dataset = args.accuracy_dataset
    use_image_sglang = args.use_image_sglang
    test_method = args.test_method

    kube_name_space = args.kube_name_space
    kube_job_type = args.kube_job_type
    kube_job_name_prefix = args.kube_job_name_prefix

    # Case-level topology, overridden by any explicit command-line value.
    case_resource_info = load_test_case_resource_info(test_case)
    if case_resource_info:
        logger.info(f"Test case resource info: {case_resource_info}")

    if not kube_job_type:
        deployment = case_resource_info.get("prefill_decode_deployment")
        kube_job_type = DEPLOYMENT_TO_KUBE_JOB_TYPE.get(deployment, "")
        if not kube_job_type:
            parser.error(
                "no --kube-job-type given and the test case does not declare a "
                f"usable {TEST_RESOURCE_INFO_NAME}['prefill_decode_deployment'] "
                f"(expected one of {sorted(DEPLOYMENT_TO_KUBE_JOB_TYPE)})"
            )
        logger.info(f"Using kube job type {kube_job_type} from {test_case}")

    def resolve_size(cli_value, key, default):
        if cli_value is not None:
            return cli_value
        value = case_resource_info.get(key)
        return default if value is None else int(value)

    node_size = resolve_size(args.node_size, "node_size", 2)
    prefill_size = resolve_size(args.prefill_size, "prefill_size", 1)
    decode_size = resolve_size(args.decode_size, "decode_size", 1)
    router_size = resolve_size(args.router_size, "router_size", 1)

    if kube_job_type == KUBE_JOB_MULTI_PD_SEPARATION and (
        prefill_size < 1 or decode_size < 1 or router_size < 0
    ):
        parser.error(
            f"pd-separation needs prefill_size>=1, decode_size>=1, router_size>=0; "
            f"got prefill={prefill_size}, decode={decode_size}, router={router_size}"
        )

    resource_info_dict = {
        KUBE_JOB_SINGLE: {"npu_size": npu_size},
        KUBE_JOB_MULTI_PD_MIX: {"node_size": node_size},
        KUBE_JOB_MULTI_PD_SEPARATION: {
            "prefill_size": prefill_size,
            "decode_size": decode_size,
            "router_size": router_size,
        },
    }

    run_npu_e2e_test_case(
        docker_image_url=docker_image_url,
        kube_name_space=kube_name_space,
        kube_job_type=kube_job_type,
        kube_job_name_prefix=kube_job_name_prefix,
        resource_info=resource_info_dict.get(kube_job_type),
        sglang_source_relative_path=sglang_source_relative_path,
        metrics_data_file=metrics_data_file,
        test_case=test_case,
        sglang_is_in_ci=sglang_is_in_ci,
        env=env,
        trouble_shotting=trouble_shotting,
        transformers_version=transformers_version,
        run_id=run_id,
        container_patches=container_patches,
        accuracy_dataset=accuracy_dataset,
        use_image_sglang=use_image_sglang,
        test_method=test_method,
    )
