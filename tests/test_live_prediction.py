from __future__ import annotations

from datastar_risk import predict_live


def test_predict_live_flags_obvious_spam_without_metadata():
    result = predict_live(
        "BUY NOW!!! FREE FREE FREE #deal #promo https://spam.example.com",
        context={"nlp_text_model": None},
    )

    assert result["risk_band"] == "High"
    assert result["label"] == "Manipulative"
    assert result["risk_score"] >= 0.65
    assert "TEXT_ONLY_METADATA_UNAVAILABLE" in result["top_reasons"]
