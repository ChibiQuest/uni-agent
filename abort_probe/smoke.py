import os
import tempfile
from pathlib import Path

import cloudpickle


def main():
    os.environ["UNIAGENT_E2E_DIR"] = tempfile.mkdtemp(prefix="abort-probe-smoke-")
    import uni_agent.gateway.gateway as gateway
    import verl.workers.rollout.vllm_rollout.vllm_async_server as module
    from abort_probe.observe import client_class, install_gateway, install_server

    install_server()
    install_gateway()
    for value in (client_class(), module.vLLMHttpServer, gateway.GatewayActor):
        data = cloudpickle.dumps(value)
        cloudpickle.loads(data)
        print(type(value).__name__, "pickle_ok", len(data))
    print("smoke_evidence", str(Path(os.environ["UNIAGENT_E2E_DIR"])))


if __name__ == "__main__":
    main()
