"""Harbor pilot. A constrained tabular classification agent, not a general shell agent."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from harbor.agents.base import BaseAgent

from pagemoe.adapters import MODELS
from pagemoe.qwen import Decoder
from research.pro_trial import score

# Models can only select from this menu. No generated command is executed.
METHODS = {
    "logistic": "make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=2000))",
    "extra trees": "ExtraTreesClassifier(n_estimators=400, max_features=.4,random_state=17)",
    "random forest": "RandomForestClassifier(n_estimators=400,max_features=.25,random_state=17)",
    "radial kernel": 'make_pipeline(StandardScaler(),SVC(C=10,gamma="scale"))',
    "boosted trees": "GradientBoostingClassifier(n_estimators=180,max_depth=2,random_state=17)",
    "sparse quadratic logistic": 'make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),LogisticRegression(C=.12,penalty="l1",solver="liblinear",max_iter=1500,random_state=17))',
    "selected-feature radial kernel": "make_pipeline(SelectKBest(f_classif,k=10),StandardScaler(),SVC(C=5))",
    "selected-feature boosted trees": "make_pipeline(SelectKBest(f_classif,k=15),GradientBoostingClassifier(max_depth=3,random_state=17))",
    "sparse linear logistic": 'make_pipeline(StandardScaler(),LogisticRegression(C=.2,penalty="l1",solver="liblinear",random_state=17))',
    "selected-interaction radial kernel": "make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),SelectKBest(f_classif,k=25),StandardScaler(),SVC(C=5))",
}
IMPORTS = """import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
"""
PROFILE = """python -B - <<'PYTHON'
import numpy as np,json
with np.load('/app/training_data.npz',allow_pickle=False) as data:
    x,y=data['X'],data['y']
    print(json.dumps(dict(rows=len(x),columns=x.shape[1],classes=len(np.unique(y)),
          finite=bool(np.isfinite(x).all()),max_absolute_linear_correlation=float(np.nanmax(abs(np.corrcoef(x.T,y)[-1,:-1]))))))
PYTHON"""
EVALUATE = """from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import json
with np.load('/app/training_data.npz',allow_pickle=False) as data:
    x,y=data['X'],data['y']
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=17)
    predictions=np.empty_like(y)
    for fit,valid in folds.split(x,y):
        predictions[valid]=predict(x[fit],y[fit],x[valid])
    print(json.dumps(float(f1_score(y,predictions,average='macro'))))
"""


def program(name):
    return (
        IMPORTS
        + "\ndef predict(X_train, y_train, X_test):\n    model = "
        + METHODS[name]
        + "\n    return model.fit(X_train,y_train).predict(X_test)\n"
    )


class TabularAgent(BaseAgent):
    @staticmethod
    def name():
        return "pagemoe-tabular"

    def version(self):
        return "0.1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        start = perf_counter()
        result = await environment.exec(command=PROFILE, timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError("training profile failed")
        profile = json.loads(result.stdout)
        if profile["classes"] != 2 or not profile["finite"] or profile["columns"] < 15:
            raise ValueError("unsupported training data")
        question = (
            instruction
            + "\nTraining summary: "
            + json.dumps(profile)
            + "\nChoose the most promising classifier for this problem."
        )
        ranks = {}
        total = 0
        for name in ("qwen3", "coder"):
            model = Decoder(None, spec=MODELS[name], tile=64)
            output = score(model, question, list(METHODS))
            del model
            total += output["tokens"]
            ranks[name] = sorted(METHODS, key=lambda k: -output["scores"][list(METHODS).index(k)])[:3]
        candidates = list(dict.fromkeys(sum(ranks.values(), [])))
        values = {}
        for name in candidates:
            cmd = (
                "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B - <<'PYTHON'\n"
                + program(name)
                + EVALUATE
                + "\nPYTHON"
            )
            result = await environment.exec(command=cmd, timeout_sec=120)
            if result.return_code != 0:
                raise RuntimeError("cross-validation failed")
            f1 = json.loads(result.stdout)
            if not 0 <= f1 <= 1:
                raise ValueError("invalid training metric")
            values[name] = f1
        choice = max(values, key=values.get)
        payload = program(choice).encode()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "regressor.py"
            path.write_bytes(payload)
            await environment.upload_file(path, "/app/regressor.py")
        check = await environment.exec(command="sha256sum /app/regressor.py")
        digest = sha256(payload).hexdigest()
        if check.return_code != 0 or check.stdout.split()[0] != digest:
            raise ValueError("submission mismatch")
        context.n_input_tokens = total
        context.n_output_tokens = len(ranks)
        context.metadata = dict(
            top3=ranks, validation=values, choice=choice, digest=digest, seconds=perf_counter() - start
        )
