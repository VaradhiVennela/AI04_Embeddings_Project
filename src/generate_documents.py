
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "knowledge_base"

DATA_DIR.mkdir(parents=True, exist_ok=True)


DOCUMENTS = [

    # ACCOUNT DOCUMENTS

    (
        "password_reset",
        "Account",
        "The customer forgot their account password "
        "and cannot sign in.",
        "Select Forgot Password on the login page. "
        "Enter the registered email address and follow "
        "the password reset link."
    ),

    (
        "account_locked",
        "Account",
        "The account is locked after multiple failed "
        "login attempts.",
        "Wait for the security lockout period to end "
        "or contact account support for verification."
    ),

    (
        "email_update",
        "Account",
        "The customer wants to change their "
        "registered email address.",
        "Open account settings, update the email "
        "address and verify the new email."
    ),

    (
        "two_factor_authentication",
        "Account",
        "The customer cannot receive a two-factor "
        "authentication verification code.",
        "Check the registered mobile number, use "
        "backup codes or contact account support."
    ),

    (
        "account_deletion",
        "Account",
        "The customer wants to permanently delete "
        "their account.",
        "Open privacy settings and submit an account "
        "deletion request after identity verification."
    ),

    # BILLING DOCUMENTS

    (
        "duplicate_payment",
        "Billing",
        "The customer was charged twice for "
        "the same transaction.",
        "Verify both transaction references and "
        "initiate a refund for the duplicate charge "
        "after confirming the payment records."
    ),

    (
        "refund_policy",
        "Billing",
        "The customer wants to request a refund "
        "for a cancelled order.",
        "Submit a refund request with the order ID. "
        "Approved refunds are returned to the "
        "original payment method."
    ),

    (
        "invoice_download",
        "Billing",
        "The customer cannot find their "
        "purchase invoice.",
        "Open the billing section, select the "
        "completed transaction and download the invoice."
    ),

    (
        "payment_failure",
        "Billing",
        "The payment transaction failed during checkout.",
        "Check the payment details, available balance "
        "and bank authorization before trying again."
    ),

    (
        "subscription_cancellation",
        "Billing",
        "The customer wants to stop recurring "
        "subscription charges.",
        "Navigate to subscription settings and "
        "disable automatic renewal before the "
        "next billing cycle."
    ),

    # DELIVERY DOCUMENTS

    (
        "delayed_shipment",
        "Delivery",
        "The package has not arrived by the "
        "estimated delivery date.",
        "Check the shipment tracking status and "
        "contact the courier if the estimated "
        "delivery date has passed."
    ),

    (
        "order_tracking",
        "Delivery",
        "The customer wants to know the current "
        "location of their package.",
        "Open order history and use the tracking "
        "number to view the shipment status."
    ),

    (
        "wrong_address",
        "Delivery",
        "The customer entered an incorrect "
        "shipping address.",
        "Update the shipping address before dispatch "
        "or contact the courier after shipment."
    ),

    (
        "damaged_package",
        "Delivery",
        "The delivered package contains damaged items.",
        "Document the damage with photographs and "
        "submit a replacement or return request."
    ),

    (
        "missing_package",
        "Delivery",
        "The tracking system shows delivered but "
        "the customer has not received the package.",
        "Verify the delivery address and contact "
        "the courier to investigate the missing shipment."
    ),

    # TECHNICAL DOCUMENTS

    (
        "application_crash",
        "Technical",
        "The software application crashes "
        "immediately after opening.",
        "Update the application, clear temporary "
        "files and review error logs before "
        "reinstalling the software."
    ),

    (
        "slow_application",
        "Technical",
        "The application responds slowly and "
        "takes too long to load.",
        "Check system resource usage, close "
        "unnecessary processes and clear the cache."
    ),

    (
        "network_connection",
        "Technical",
        "The application cannot connect to the server.",
        "Verify internet connectivity, firewall "
        "settings and server availability."
    ),

    (
        "software_update",
        "Technical",
        "The customer cannot install the "
        "latest software update.",
        "Verify available storage and system "
        "compatibility, then restart the update."
    ),

    (
        "database_error",
        "Technical",
        "The application reports a database "
        "connection error.",
        "Check the database service, credentials, "
        "network connection and application logs."
    )
]


def main():

    for name, category, symptoms, resolution in DOCUMENTS:

        content = f"""# {name.replace("_", " ").title()}

Category: {category}

## Symptoms

{symptoms}

## Resolution

{resolution}
"""

        file_path = DATA_DIR / f"{name}.md"

        file_path.write_text(
            content,
            encoding="utf-8"
        )

        print("Created:", file_path.name)

    print("\n===== DOCUMENT GENERATION =====")
    print("Total documents:", len(DOCUMENTS))
    print("Markdown generation completed.")


if __name__ == "__main__":
    main()
