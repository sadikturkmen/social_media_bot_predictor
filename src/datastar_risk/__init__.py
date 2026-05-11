"""Public package facade for the Datastar manipulation risk pipeline."""

__all__ = ["MODEL_VERSION", "predict_live"]


def __getattr__(name: str):
    if name == "MODEL_VERSION":
        from datastar_risk.config import MODEL_VERSION

        return MODEL_VERSION
    if name == "predict_live":
        from datastar_risk.inference import predict_live

        return predict_live
    raise AttributeError(f"module 'datastar_risk' has no attribute {name!r}")
