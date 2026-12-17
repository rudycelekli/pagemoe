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
        return "2"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        index = int(os.environ["METHOD"])
        task = os.environ["TASK_NAME"]
        payload = program(task, index)
        remote, output = {
            "microarch-modeling": ("/root/solver.py", "/root/model.onnx"),
            "navigation-sensor-calibration": ("/root/results/solver.py", None),
            "small-area-equivalence": ("/app/small_area_submission/solve.py", None),
            "sparse-network-assimilation": ("/app/solver.py", "/app/result.npz"),
        }[task]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "solver.py"
            path.write_bytes(payload)
            await environment.upload_file(path, remote)
        digest = sha256(payload).hexdigest()
        check = await environment.exec(command="sha256sum " + remote, timeout_sec=30)
        if check.return_code or check.stdout.split()[0] != digest:
            raise ValueError("submission digest mismatch")
        if output:
            command = "python3 " + remote
            if task == "sparse-network-assimilation":
                command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 " + command
            result = await environment.exec(command=command, timeout_sec=1200)
            if result.return_code:
                raise RuntimeError("numerical method failed")
            check = await environment.exec(command="test -s " + output, timeout_sec=30)
            if check.return_code:
                raise RuntimeError("missing numerical artifact")
        context.metadata = dict(id=index, task=task, digest=digest)
