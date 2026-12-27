import os
import html
from datetime import datetime
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np
import pandas as pd
import qrcode
import streamlit as st
from PIL import Image
from xgboost import XGBClassifier

st.set_page_config(
    page_title="UPI Shield — QR Code Fraud Checker",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURE_COLS = [
    'amount', 'avg_amount_30d', 'hour', 'device_change', 'txn_frequency',
    'failed_attempts', 'location_change', 'account_age_days', 'ip_risk_score',
    'vpa_new_handle', 'velocity_10min', 'remote_access_flag', 'mule_account_link'
]

SAMPLE_QRS = {
    "Sample: Legit Shop QR": "upi://pay?pa=sharmastores@okaxis&pn=Sharma%20Stores&mc=5411&cu=INR",
    "Sample: Refund Scam QR": "upi://pay?pa=fastrefund9981@ybl&pn=Instant%20Refund%20Claim&am=45000&tn=Scan%20to%20Receive%20Cashback&cu=INR",
    "Sample: Phishing Link QR": "http://kyc-upi-verify-alert.xyz/claim-now",
}


@st.cache_resource
def load_model():
    clf = XGBClassifier()
    clf.load_model(os.path.join(BASE_DIR, "upi_fraud_xgb.ubj"))
    return clf


def make_sample_qr(payload):
    return qrcode.make(payload).convert("RGB")


def decode_qr(img_rgb):
    detector = cv2.QRCodeDetector()
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    data, _, _ = detector.detectAndDecode(bgr)
    if data:
        return data.strip()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    data, _, _ = detector.detectAndDecode(gray)
    if data:
        return data.strip()
    upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    data, _, _ = detector.detectAndDecode(upscaled)
    return data.strip() if data else ""


def render_card(status, color, bg, risk_pct, ml_pct, details, findings):
    items_html = "".join(f"<li style='margin:6px 0;'>{html.escape(f)}</li>" for f in findings)
    rows_html = "".join(
        f"<tr><td style='padding:6px 10px;color:#475569;font-weight:600;'>{html.escape(k)}</td>"
        f"<td style='padding:6px 10px;color:#0f172a;word-break:break-all;'>{html.escape(str(v))}</td></tr>"
        for k, v in details.items()
    )
    ml_line = (
        f"<div style='font-size:13px;color:#475569;margin-top:4px;'>XGBoost Behavioral Risk: <b>{ml_pct:.1f}%</b></div>"
        if ml_pct is not None else ""
    )
    return (
        f"<div style='border:2px solid {color};background:{bg};border-radius:16px;padding:22px;font-family:system-ui,sans-serif;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'>"
        f"<div style='font-size:22px;font-weight:800;color:{color};'>{html.escape(status)}</div>"
        f"<div style='background:{color};color:white;padding:6px 14px;border-radius:999px;font-weight:700;font-size:14px;'>"
        f"Risk Score: {risk_pct:.1f}%</div></div>"
        f"{ml_line}"
        f"<div style='margin:14px 0;background:#e2e8f0;height:10px;border-radius:999px;overflow:hidden;'>"
        f"<div style='width:{min(max(risk_pct, 2), 100):.1f}%;background:{color};height:100%;'></div></div>"
        f"<div style='background:white;border-radius:12px;padding:12px;margin-top:14px;border:1px solid #e2e8f0;'>"
        f"<div style='font-weight:700;color:#0f172a;margin-bottom:6px;'>Decoded QR Details</div>"
        f"<table style='width:100%;border-collapse:collapse;font-size:14px;'>{rows_html}</table></div>"
        f"<div style='margin-top:14px;'>"
        f"<div style='font-weight:700;color:#0f172a;margin-bottom:4px;'>Security Checks</div>"
        f"<ul style='margin:0;padding-left:20px;color:#1e293b;font-size:14px;'>{items_html}</ul></div></div>"
    )


def analyze_qr(img_rgb, planned_amount, telemetry_mode, model):
    raw_text = decode_qr(img_rgb)
    if not raw_text:
        return render_card(
            "UNREADABLE QR CODE", "#d97706", "#fffbeb", 50.0, None,
            {"Status": "Could not detect a QR code"},
            ["Try cropping closer to the QR square or uploading a sharper screenshot."],
        )

    lower_text = raw_text.lower()

    if lower_text.startswith(("http://", "https://")):
        return render_card(
            "HIGH RISK — PHISHING LINK", "#dc2626", "#fef2f2", 98.0, None,
            {"Detected Type": "External Website URL (Not UPI)", "URL Found": raw_text},
            [
                "Legitimate UPI payment QR codes start with 'upi://pay?', not a website link.",
                "Do not open this link or enter your UPI PIN, OTP, or bank details.",
            ],
        )

    if lower_text.startswith("upi://mandate"):
        return render_card(
            "CAUTION — AUTOPAY MANDATE", "#d97706", "#fffbeb", 72.0, None,
            {"Detected Type": "UPI AutoPay Mandate", "Raw Data": raw_text},
            [
                "This QR sets up a recurring AutoPay deduction, not a single payment.",
                "Only approve if you intentionally subscribed to a trusted merchant.",
            ],
        )

    if not lower_text.startswith("upi://pay"):
        return render_card(
            "NOT A UPI PAYMENT QR", "#d97706", "#fffbeb", 60.0, None,
            {"Detected Content": raw_text},
            ["This QR code does not follow the NPCI 'upi://pay?' payment format."],
        )

    parsed = urlparse(raw_text)
    params = parse_qs(parsed.query)
    pa = params.get("pa", [""])[0]
    pn = params.get("pn", ["Not Provided"])[0]
    mc = params.get("mc", [""])[0]
    tn = params.get("tn", ["None"])[0]
    am_str = params.get("am", [""])[0]

    qr_amount = None
    if am_str:
        try:
            qr_amount = float(am_str)
        except ValueError:
            qr_amount = None

    final_amount = qr_amount if (qr_amount is not None and qr_amount > 0) else float(planned_amount or 500)
    qr_type = "Dynamic (Locked Amount)" if qr_amount else "Static (Open Amount)"

    findings = ["Valid NPCI 'upi://pay?' structure detected."]
    rule_risk = 0.0
    vpa_new_flag = 0

    if not pa or "@" not in pa:
        rule_risk += 45.0
        findings.append("Missing or malformed Payee UPI ID (pa).")

    scam_words = ["refund", "cashback", "prize", "lottery", "kyc", "claim", "reward", "bonus", "helpdesk", "support"]
    combined_meta = f"{pa} {pn} {tn}".lower()
    matched_words = [w for w in scam_words if w in combined_meta]
    if matched_words:
        rule_risk += 65.0
        vpa_new_flag = 1
        findings.append(f"Scam keyword detected ({', '.join(matched_words)}): You never scan a UPI QR to receive money.")

    if mc and mc != "0000":
        findings.append(f"Merchant Category Code present (mc={mc}).")
    else:
        vpa_new_flag = 1
        rule_risk += 12.0
        findings.append("Personal / unverified merchant QR (no Merchant Category Code).")

    if qr_amount and qr_amount >= 20000:
        rule_risk += 25.0
        findings.append(f"High locked amount embedded directly in QR (INR {qr_amount:,.2f}).")

    now_hour = datetime.now().hour
    if telemetry_mode == "Normal Session (Trusted Device)":
        ctx = dict(
            avg_amount_30d=2500, hour=now_hour, device_change=0, txn_frequency=3,
            failed_attempts=0, location_change=0, account_age_days=650,
            ip_risk_score=14, velocity_10min=1, remote_access_flag=0, mule_account_link=0,
        )
    elif telemetry_mode == "Suspicious Session (New Device + High IP Risk)":
        ctx = dict(
            avg_amount_30d=2500, hour=2, device_change=1, txn_frequency=7,
            failed_attempts=2, location_change=1, account_age_days=30,
            ip_risk_score=78, velocity_10min=4, remote_access_flag=0, mule_account_link=0,
        )
        findings.append("Simulated bank alert: New device, location shift, and elevated IP risk.")
    else:
        ctx = dict(
            avg_amount_30d=2500, hour=2, device_change=1, txn_frequency=9,
            failed_attempts=3, location_change=1, account_age_days=18,
            ip_risk_score=88, velocity_10min=5, remote_access_flag=1, mule_account_link=1,
        )
        findings.append("Simulated bank alert: Screen-sharing active and recipient linked to mule network.")

    row = pd.DataFrame([{
        'amount': final_amount,
        'avg_amount_30d': ctx['avg_amount_30d'],
        'hour': ctx['hour'],
        'device_change': ctx['device_change'],
        'txn_frequency': ctx['txn_frequency'],
        'failed_attempts': ctx['failed_attempts'],
        'location_change': ctx['location_change'],
        'account_age_days': ctx['account_age_days'],
        'ip_risk_score': ctx['ip_risk_score'],
        'vpa_new_handle': vpa_new_flag,
        'velocity_10min': ctx['velocity_10min'],
        'remote_access_flag': ctx['remote_access_flag'],
        'mule_account_link': ctx['mule_account_link'],
    }])[FEATURE_COLS]

    ml_prob = float(model.predict_proba(row)[0, 1]) * 100.0
    combined_risk = min(99.9, max(ml_prob, rule_risk * 0.7 + ml_prob * 0.45))

    if combined_risk >= 60:
        status, color, bg = "HIGH FRAUD RISK — DO NOT PAY", "#dc2626", "#fef2f2"
    elif combined_risk >= 25:
        status, color, bg = "CAUTION — VERIFY PAYEE FIRST", "#d97706", "#fffbeb"
    else:
        status, color, bg = "LIKELY LEGITIMATE UPI QR", "#16a34a", "#f0fdf4"

    details = {
        "Payee Name (pn)": pn,
        "Payee UPI ID (pa)": pa or "Missing",
        "QR Type": qr_type,
        "Amount Checked": f"INR {final_amount:,.2f}",
        "Transaction Note": tn,
    }
    return render_card(status, color, bg, combined_risk, ml_prob, details, findings)


# Header banner
st.markdown(
    "<div style='background:linear-gradient(135deg,#1e1b4b,#312e81,#4338ca);color:white;padding:28px 32px;border-radius:18px;margin-bottom:20px;font-family:system-ui,sans-serif;'>"
    "<div style='font-size:13px;letter-spacing:1.2px;text-transform:uppercase;opacity:0.85;font-weight:700;'>AI-Powered Payment Safety</div>"
    "<h1 style='margin:6px 0 8px 0;font-size:30px;font-weight:800;color:white;'>UPI Shield — QR Code Fraud Checker</h1>"
    "<p style='margin:0;font-size:15px;opacity:0.92;'>Upload any UPI QR code image to inspect payee metadata, catch phishing links, and score fraud risk with your trained XGBoost model.</p>"
    "</div>",
    unsafe_allow_html=True,
)

model = load_model()
col_left, col_right = st.columns([5, 7], gap="large")

with col_left:
    input_mode = st.radio(
        "Select QR Source",
        ["Upload QR Image"] + list(SAMPLE_QRS.keys()),
    )

    pil_image = None
    if input_mode == "Upload QR Image":
        uploaded = st.file_uploader("Upload a UPI QR Code (PNG / JPG)", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is not None:
            pil_image = Image.open(uploaded).convert("RGB")
    else:
        pil_image = make_sample_qr(SAMPLE_QRS[input_mode])

    if pil_image is not None:
        st.image(pil_image, caption="Selected QR Code", width=240)

    planned_amount = st.number_input(
        "Amount You Plan to Pay (INR) — ignored if QR locks amount",
        min_value=1.0,
        value=500.0,
        step=50.0,
    )

    with st.expander("Live Device & Bank Context (Optional Demo Mode)"):
        telemetry_mode = st.radio(
            "Simulate Real-Time Banking Signals",
            [
                "Normal Session (Trusted Device)",
                "Suspicious Session (New Device + High IP Risk)",
                "Active Scam (Screen-Share + Mule Link)",
            ],
        )

with col_right:
    if pil_image is None:
        st.markdown(
            "<div style='border:2px dashed #cbd5e1;border-radius:16px;padding:36px;text-align:center;color:#64748b;font-family:system-ui,sans-serif;'>"
            "<div style='font-size:18px;font-weight:700;color:#334155;'>No QR Code Selected Yet</div>"
            "<p style='margin-top:8px;'>Upload a UPI QR screenshot on the left—or pick one of the 3 built-in sample QR codes.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        img_rgb = np.array(pil_image, dtype=np.uint8)
        result_html = analyze_qr(img_rgb, planned_amount, telemetry_mode, model)
        st.markdown(result_html, unsafe_allow_html=True)
