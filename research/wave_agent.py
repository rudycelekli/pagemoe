"""Harbor upload adapter for preselected public wave solver IDs."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from harbor.agents.base import BaseAgent
from research.wave_harness import TASKS, program


class WaveAgent(BaseAgent):
    @staticmethod
    def name():
        return "wave-method"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        index = int(os.environ["METHOD"])
        task = os.environ["TASK_NAME"]
        if task not in TASKS:
            raise ValueError("unknown task")
        payload = program(index)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "solution.py"
            path.write_bytes(payload)
            await environment.upload_file(path, "/app/solution.py")
        digest = sha256(payload).hexdigest()
        check = await environment.exec(command="sha256sum /app/solution.py", timeout_sec=30)
        if check.return_code or check.stdout.split()[0] != digest:
            raise ValueError("submission digest mismatch")
        context.metadata = dict(id=index, task=task, digest=digest)
