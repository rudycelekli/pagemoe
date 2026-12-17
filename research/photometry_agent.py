"""Harbor adapter for one fixed public numerical method."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent

from research.photometry_harness import program


class PhotometryAgent(BaseAgent):
    @staticmethod
    def name():
        return "photometry-method"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        index = int(os.environ["METHOD"])
        task = os.environ["TASK_NAME"]
        payload = program(task, index)
        variable = task == "variable-star-vetting"
        remote = "/root/solver.py" if variable else "/app/vetter/vet.py"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "solver.py"
            path.write_bytes(payload)
            await environment.upload_file(path, remote)
        digest = sha256(payload).hexdigest()
        check = await environment.exec(command="sha256sum " + remote, timeout_sec=30)
        if check.return_code or check.stdout.split()[0] != digest:
            raise ValueError("submission digest mismatch")
        if variable:
            result = await environment.exec(
                command="/opt/venv/bin/python /root/solver.py", timeout_sec=1200
            )
            if result.return_code:
                raise RuntimeError("catalog generation failed")
            check = await environment.exec(command="test -s /root/results/output.csv", timeout_sec=30)
            if check.return_code:
                raise RuntimeError("missing catalog")
        context.metadata = dict(id=index, task=task, digest=digest)
