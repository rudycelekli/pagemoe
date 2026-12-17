"""Harbor adapter for one fixed public numerical method."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent

from research.engineering_harness import program


class EngineeringAgent(BaseAgent):
    @staticmethod
    def name():
        return "engineering-method"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        index = int(os.environ["METHOD"])
        task = os.environ["TASK_NAME"]
        payload = program(task, index)
        ipc = task == "microarch-modeling"
        remote = "/root/solver.py" if ipc else "/root/results/solver.py"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "solver.py"
            path.write_bytes(payload)
            await environment.upload_file(path, remote)
        digest = sha256(payload).hexdigest()
        check = await environment.exec(command="sha256sum " + remote, timeout_sec=30)
        if check.return_code or check.stdout.split()[0] != digest:
            raise ValueError("submission digest mismatch")
        if ipc:
            result = await environment.exec(command="python3 /root/solver.py", timeout_sec=1200)
            if result.return_code:
                raise RuntimeError("IPC model generation failed")
            check = await environment.exec(command="test -s /root/model.onnx", timeout_sec=30)
            if check.return_code:
                raise RuntimeError("missing IPC artifact")
        context.metadata = dict(id=index, task=task, digest=digest)
