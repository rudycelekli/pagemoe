"""Harbor adapter for one fixed public numerical method."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent

from research.operations_harness import program


class OperationsAgent(BaseAgent):
    @staticmethod
    def name():
        return "operations-method"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        index = int(os.environ["METHOD"])
        task = os.environ["TASK_NAME"]
        payload = program(task, index)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "solver.py"
            path.write_bytes(payload)
            await environment.upload_file(path, "/app/solver.py")
        digest = sha256(payload).hexdigest()
        check = await environment.exec(command="sha256sum /app/solver.py", timeout_sec=30)
        if check.return_code or check.stdout.split()[0] != digest:
            raise ValueError("submission digest mismatch")
        if task == "certified-sparse-regression":
            result = await environment.exec(command="python /app/solver.py", timeout_sec=1200)
            if result.return_code:
                raise RuntimeError("certificate generation failed")
            check = await environment.exec(command="test -s /app/results.json", timeout_sec=30)
            if check.return_code:
                raise RuntimeError("missing certificate")
        context.metadata = dict(id=index, task=task, digest=digest)
