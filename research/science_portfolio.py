"""Harbor adapter. Only numeric strategy indices cross the tool boundary."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from harbor.agents.base import BaseAgent
from pagemoe.adapters import MODELS
from pagemoe.qwen import prepare
from research.science_rank import worker
from research.science_team import TOOLS, participants, questions, policy


class PortfolioAgent(BaseAgent):
    @staticmethod
    def name():
        return "pagemoe-portfolio"

    def version(self):
        return "0.1"

    async def setup(self, environment):
        for name in participants(os.environ["ARM"]):
            prepare(Path(os.environ["RUNNER_TEMP"]) / name, MODELS[name])

    async def run(self, instruction, environment, context):
        task, arm = os.environ["PROBLEM"], os.environ["ARM"]
        start = perf_counter()
        queries = questions(task, instruction)
        engine = os.environ.get("RANK_ENGINE", "stream")
        if engine not in ("stream", "branch"):
            raise ValueError("unknown ranking engine")
        records = []
        for name in participants(arm):
            records.append(
                worker(Path(os.environ["RUNNER_TEMP"]), [name], 8, queries, branch=engine == "branch")
            )
        selected = policy(arm, records)
        inference = perf_counter() - start
        tool = Path(TOOLS[task].__file__)
        await environment.upload_file(tool, "/tmp/solver.py")
        cmd = "python3 /tmp/solver.py " + " ".join(map(str, selected))
        result = await environment.exec(command=cmd, timeout_sec=650)
        if result.return_code:
            raise RuntimeError("science solver failed")
        submission = json.loads(result.stdout)
        target = "cat /app/protect_tables.py"
        if task == "spin":
            target = "cat " + " ".join(f"/root/artifacts/spins_{i}.txt" for i in range(6))
        check = await environment.exec(command=target + " | sha256sum", timeout_sec=30)
        if check.return_code or check.stdout.split()[0] != submission["digest"]:
            raise ValueError("submission bytes changed")
        context.n_input_tokens = sum(
            c["tokens"] for rec in records for calls in rec["calls"].values() for c in calls
        )
        context.n_output_tokens = len(records) * len(queries)
        context.metadata = dict(
            engine=engine,
            problem=task,
            arm=arm,
            records=records,
            selected=selected,
            instruction=sha256(instruction.strip().encode()).hexdigest(),
            tool=sha256(tool.read_bytes()).hexdigest(),
            submission=submission,
            inferenceSeconds=inference,
            agentSeconds=perf_counter() - start,
        )
