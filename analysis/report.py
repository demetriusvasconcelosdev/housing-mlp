import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics


def write_report(b, pred, out):
    print("MAE", metrics.mean_absolute_error(b, pred), "R2", metrics.r2_score(b, pred))
    plt.scatter(b, pred, alpha=0.65)
    plt.plot([b.min(), b.max()], [b.min(), b.max()], "k--")
    plt.xlabel("Observed")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(out / "evaluation.png")

    plt.close("all")
