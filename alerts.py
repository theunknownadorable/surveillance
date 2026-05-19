import time
import logging

# ==========================================
# CONFIGURATION
# ==========================================

# List of action names that trigger email alerts
DANGEROUS_CLASSES = ["fight", "crouch", "loiter"]

# How long to wait before sending another alert for the same class
ALERT_COOLDOWN_SECONDS = 120  # 2 minutes

# Recipient email address
ALERT_RECIPIENT_EMAIL = "24099@tkmce.ac.in"

# ==========================================
# STATE
# ==========================================

# Dict to track last alert time per class
_last_alert_times = {}

def send_danger_email(class_name: str, confidence: float):
    """
    Placeholder for actual email sending logic.
    For now, it logs to the console.
    """
    logging.warning(
        f"!!! [ALERT] Dangerous action detected: {class_name.upper()} "
        f"with {confidence:.2%} confidence. Sending notification to {ALERT_RECIPIENT_EMAIL} (PLACEHOLDER) !!!"
    )
    # TODO: Add real smtplib or API-based email sending here in the future.

def check_and_trigger_alert(class_name: str, confidence: float, use_cooldown: bool = True):
    """
    Checks if a class is dangerous and triggers an alert if not on cooldown.
    """
    if class_name not in DANGEROUS_CLASSES:
        return

    now = time.time()
    
    if use_cooldown:
        last_time = _last_alert_times.get(class_name, 0)
        if (now - last_time) < ALERT_COOLDOWN_SECONDS:
            # Still on cooldown
            return

    # Trigger alert
    send_danger_email(class_name, confidence)
    
    if use_cooldown:
        _last_alert_times[class_name] = now
