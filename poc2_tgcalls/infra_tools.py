"""
Tools de infra que clau-live puede invocar via Gemini Live function calling.

Read-only por ahora: solo consultas, nada de mutaciones.
"""
import asyncio
import json
import aiohttp


SWITCHBOARD_URL = os.environ.get("SWITCHBOARD_URL", "http://localhost:8888")
TIMEOUT = aiohttp.ClientTimeout(total=3)
KUBECTL_TIMEOUT = 5.0


async def _get(path: str) -> dict | None:
    try:
        async with aiohttp.ClientSession(timeout=TIMEOUT) as s:
            async with s.get(f"{SWITCHBOARD_URL}{path}") as r:
                if r.status == 200:
                    return await r.json()
                return None
    except Exception:
        return None


async def get_gpu_status() -> dict:
    """Devuelve el estado del GPU Switchboard del AI Server.

    Incluye qué profile está activo (qwen / flux / gemma / default), servicios
    corriendo con su salud, y uso de VRAM.
    """
    data = await _get("/status")
    if data is None:
        return {"error": "GPU Switchboard unreachable at " + SWITCHBOARD_URL}
    return data


async def is_service_active(service: str) -> dict:
    """Chequea si un servicio específico está activo en la GPU.

    Args:
        service: nombre del servicio. Valores conocidos: 'flux', 'gemma', 'qwen',
                 'qwen-vl', 'whisper'. (case-insensitive)
    """
    data = await get_gpu_status()
    if "error" in data:
        return data
    service_lower = service.lower()
    services = data.get("services", {})
    profile = data.get("profile", "unknown")

    # match con tolerancia: 'flux' matchea con 'flux', 'flux-dev', etc.
    matched = None
    for name, info in services.items():
        if service_lower in name.lower() or name.lower() in service_lower:
            matched = (name, info)
            break

    if matched is None:
        return {
            "service": service,
            "active": False,
            "profile_activo": profile,
            "razon": f"el servicio '{service}' NO está activo. Profile actual: '{profile}'",
        }
    name, info = matched
    return {
        "service": name,
        "active": info.get("active", False),
        "healthy": info.get("healthy", False),
        "profile_activo": profile,
    }


# ---------- K3s tools ----------

async def _kubectl(*args: str) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        "kubectl", *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=KUBECTL_TIMEOUT)
    except asyncio.TimeoutError:
        proc.kill()
        return -1, "", "kubectl timeout"
    return proc.returncode, out.decode("utf-8", "ignore"), err.decode("utf-8", "ignore")


async def get_nodes_status() -> dict:
    """Estado de los nodos del cluster K3s (Ready/NotReady)."""
    rc, out, err = await _kubectl("get", "nodes", "-o", "json")
    if rc != 0:
        return {"error": err.strip() or "kubectl error"}
    data = json.loads(out)
    nodes = []
    for n in data.get("items", []):
        meta = n.get("metadata", {})
        status = n.get("status", {})
        ready = "Unknown"
        for c in status.get("conditions", []):
            if c.get("type") == "Ready":
                ready = "Ready" if c.get("status") == "True" else "NotReady"
                break
        nodes.append({
            "name": meta.get("name"),
            "status": ready,
            "internal_ip": next((a["address"] for a in status.get("addresses", []) if a.get("type") == "InternalIP"), None),
            "version": status.get("nodeInfo", {}).get("kubeletVersion"),
        })
    return {"nodes": nodes, "total": len(nodes), "ready": sum(1 for x in nodes if x["status"] == "Ready")}


async def get_pods_status(namespace: str | None = None) -> dict:
    """Lista pods con su estado. Si namespace es None, busca en todos."""
    args = ["get", "pods", "-o", "json"]
    args += ["-n", namespace] if namespace else ["-A"]
    rc, out, err = await _kubectl(*args)
    if rc != 0:
        return {"error": err.strip() or "kubectl error"}
    data = json.loads(out)
    pods = []
    issues = []
    for p in data.get("items", []):
        meta = p.get("metadata", {})
        status = p.get("status", {})
        phase = status.get("phase", "?")
        cs = status.get("containerStatuses", []) or []
        ready = sum(1 for c in cs if c.get("ready"))
        total = len(cs)
        restarts = sum(c.get("restartCount", 0) for c in cs)
        # detectar problemas
        problem = None
        if phase not in ("Running", "Succeeded"):
            problem = phase
        for c in cs:
            wait = c.get("state", {}).get("waiting") or {}
            if wait.get("reason") in ("CrashLoopBackOff", "ImagePullBackOff", "ErrImagePull", "CreateContainerConfigError"):
                problem = wait.get("reason")
                break
        item = {
            "name": meta.get("name"),
            "namespace": meta.get("namespace"),
            "phase": phase,
            "ready": f"{ready}/{total}" if total else "0/0",
            "restarts": restarts,
        }
        if problem:
            item["problem"] = problem
            issues.append(item)
        pods.append(item)
    return {
        "total": len(pods),
        "issues_count": len(issues),
        "issues": issues[:10],  # cap por si hay muchos
        # solo devolvemos pods completos si son pocos, sino solo issues + summary
        "pods": pods if len(pods) <= 30 else None,
        "summary": f"{len(pods)} pods total, {len(issues)} con problemas" if len(pods) > 30 else None,
    }


async def get_pod_logs(pod: str, namespace: str = "default", tail: int = 50) -> dict:
    """Ultimas N lineas de logs de un pod."""
    rc, out, err = await _kubectl("logs", "-n", namespace, pod, f"--tail={tail}")
    if rc != 0:
        return {"error": err.strip() or "kubectl error"}
    lines = out.strip().split("\n")
    return {"pod": pod, "namespace": namespace, "lines_count": len(lines), "logs": "\n".join(lines[-tail:])}


async def get_namespaces() -> dict:
    """Lista namespaces del cluster con conteo de pods en cada uno."""
    rc1, out_ns, err1 = await _kubectl("get", "ns", "-o", "json")
    if rc1 != 0:
        return {"error": err1.strip() or "kubectl error"}
    rc2, out_pods, err2 = await _kubectl("get", "pods", "-A", "-o", "json")
    pod_count_by_ns: dict[str, int] = {}
    if rc2 == 0:
        for p in json.loads(out_pods).get("items", []):
            ns = p.get("metadata", {}).get("namespace", "?")
            pod_count_by_ns[ns] = pod_count_by_ns.get(ns, 0) + 1
    namespaces = []
    for n in json.loads(out_ns).get("items", []):
        name = n.get("metadata", {}).get("name")
        phase = n.get("status", {}).get("phase", "?")
        namespaces.append({"name": name, "phase": phase, "pods": pod_count_by_ns.get(name, 0)})
    return {"total": len(namespaces), "namespaces": namespaces}


async def get_services(namespace: str | None = None) -> dict:
    """Lista services del cluster (con tipo y puertos). Si namespace=None, busca en todos."""
    args = ["get", "svc", "-o", "json"]
    args += ["-n", namespace] if namespace else ["-A"]
    rc, out, err = await _kubectl(*args)
    if rc != 0:
        return {"error": err.strip() or "kubectl error"}
    services = []
    for s in json.loads(out).get("items", []):
        meta = s.get("metadata", {})
        spec = s.get("spec", {})
        ports = []
        for p in spec.get("ports", []) or []:
            entry = f"{p.get('port')}"
            if p.get("nodePort"):
                entry += f"->{p.get('nodePort')}"
            if p.get("name"):
                entry = f"{p.get('name')}:{entry}"
            ports.append(entry)
        services.append({
            "name": meta.get("name"),
            "namespace": meta.get("namespace"),
            "type": spec.get("type"),
            "cluster_ip": spec.get("clusterIP"),
            "ports": ports,
        })
    return {"total": len(services), "services": services if len(services) <= 40 else services[:40], "truncated": len(services) > 40}


# ---------- Function declarations para Gemini Live ----------

def gemini_tool_declarations() -> list[dict]:
    """Estructura JSON de function declarations consumida por LiveConnectConfig.tools."""
    return [
        # --- GPU / AI Server ---
        {
            "name": "get_gpu_status",
            "description": (
                "Devuelve el estado del GPU Switchboard del AI Server: qué profile "
                "está activo (qwen/flux/gemma/default), servicios corriendo y uso de VRAM. "
                "Usar cuando Carlos pregunte sobre el estado general de la GPU o servicios IA."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "is_service_active",
            "description": (
                "Chequea si un servicio especifico está corriendo en la GPU del AI Server. "
                "Usar cuando Carlos pregunte por un servicio concreto: '¿está activo flux?', "
                "'¿corre Gemma 4?', '¿qwen está prendido?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "description": "Nombre del servicio: flux, gemma, qwen, qwen-vl, whisper",
                    }
                },
                "required": ["service"],
            },
        },
        # --- K3s ---
        {
            "name": "get_nodes_status",
            "description": (
                "Estado de los nodos del cluster K3s de Carlos (master + workers). "
                "Devuelve cuáles están Ready y cuáles NotReady. "
                "Usar cuando Carlos pregunte por el cluster, los nodos, o si todo está sano a nivel infraestructura."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "get_pods_status",
            "description": (
                "Lista pods del cluster K3s y reporta cuáles tienen problemas "
                "(CrashLoopBackOff, ImagePullBackOff, Pending, etc.). "
                "Usar cuando Carlos pregunte si hay algún pod loquito, si todo está corriendo, "
                "o quiera saber el estado general del cluster a nivel pods. "
                "Si pasa un namespace, solo busca en ese; sino busca en todos."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Namespace de K3s (opcional). Ej: 'claude', 'rag-multimodal', 'agents'. Si no se pasa, busca en todos.",
                    }
                },
            },
        },
        {
            "name": "get_pod_logs",
            "description": (
                "Devuelve las ultimas lineas de logs de un pod especifico. "
                "Usar cuando Carlos quiera saber por qué un pod está fallando o pidiendo info concreta de un pod."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pod": {"type": "string", "description": "Nombre exacto del pod"},
                    "namespace": {"type": "string", "description": "Namespace del pod"},
                    "tail": {"type": "integer", "description": "Cantidad de lineas (default 50)"},
                },
                "required": ["pod", "namespace"],
            },
        },
        {
            "name": "get_namespaces",
            "description": (
                "Lista todos los namespaces del cluster K3s con cuántos pods tiene cada uno. "
                "Usar cuando Carlos pregunte qué namespaces hay, qué corre en el cluster a alto nivel."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "get_services",
            "description": (
                "Lista los services del cluster K3s con tipo (ClusterIP/NodePort/LoadBalancer) y puertos. "
                "Usar cuando Carlos pregunte qué services hay, en qué puerto está expuesto algo, "
                "o quiera ver endpoints. Si pasa namespace, filtra; sino lista todos."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Namespace (opcional). Si se omite, busca en todos.",
                    }
                },
            },
        },
    ]


# Mapping nombre -> coroutine
TOOL_HANDLERS = {
    "get_gpu_status": lambda **kw: get_gpu_status(),
    "is_service_active": lambda service, **kw: is_service_active(service),
    "get_nodes_status": lambda **kw: get_nodes_status(),
    "get_pods_status": lambda namespace=None, **kw: get_pods_status(namespace),
    "get_pod_logs": lambda pod, namespace="default", tail=50, **kw: get_pod_logs(pod, namespace, tail),
    "get_namespaces": lambda **kw: get_namespaces(),
    "get_services": lambda namespace=None, **kw: get_services(namespace),
}


async def dispatch(name: str, args: dict) -> dict:
    """Ejecuta una tool por nombre. Devuelve dict serializable."""
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return {"error": f"tool desconocida: {name}"}
    try:
        return await handler(**(args or {}))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    # Smoke test
    async def main():
        print("get_gpu_status:")
        print(await get_gpu_status())
        print("\nis_service_active('flux'):")
        print(await is_service_active("flux"))
        print("\nis_service_active('qwen'):")
        print(await is_service_active("qwen"))
    asyncio.run(main())
