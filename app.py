import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Transaction Monitor", layout="wide")

# The model bundle is created by the training notebook. This app validates it
# but does not retrain or modify the trained model.
EXPECTED_FEATURES = [
    "log_amount",
    "amount_ratio",
    "transactions_last_hour",
    "log_gap",
    "log_age",
]

REQUIRED_COLUMNS = [
    "transaction_id",
    "amount",
    "customer_typical_amount",
    "transactions_last_hour",
    "minutes_since_previous",
    "account_age_days",
]

NUMERIC_COLUMNS = [
    "amount",
    "customer_typical_amount",
    "transactions_last_hour",
    "minutes_since_previous",
    "account_age_days",
]


def load_and_validate_model():
    """Load the existing model bundle and verify it can score a test row."""
    bundle = joblib.load("model.joblib")

    if not isinstance(bundle, dict):
        raise ValueError("The model file does not contain the expected model bundle.")

    required_keys = {"model", "history_scores", "features"}
    missing_keys = required_keys.difference(bundle.keys())
    if missing_keys:
        raise ValueError(
            "The model bundle is missing required components: "
            + ", ".join(sorted(missing_keys))
        )

    loaded_model = bundle["model"]
    loaded_history_scores = np.asarray(bundle["history_scores"], dtype=float)
    loaded_features = list(bundle["features"])

    if not callable(getattr(loaded_model, "score_samples", None)):
        raise ValueError("The saved model does not support transaction scoring.")

    if loaded_history_scores.ndim != 1 or loaded_history_scores.size == 0:
        raise ValueError("Historical reference scores are empty or have an invalid format.")

    if not np.isfinite(loaded_history_scores).all():
        raise ValueError("Historical reference scores contain missing or invalid values.")

    if loaded_features != EXPECTED_FEATURES:
        raise ValueError(
            "The saved model feature configuration does not match the features "
            "used by this application."
        )

    model_feature_count = getattr(loaded_model, "n_features_in_", None)
    if model_feature_count != len(loaded_features):
        raise ValueError(
            "The saved model expects a different number of features than the app provides."
        )

    # A harmless test call confirms that the model is able to return a valid score.
    test_row = pd.DataFrame([[0.0, 1.0, 1.0, 1.0, 1.0]], columns=loaded_features)
    test_score = loaded_model.score_samples(test_row)[0]

    if not np.isfinite(test_score):
        raise ValueError("The saved model returned an invalid score during its readiness check.")

    return loaded_model, loaded_history_scores, loaded_features


# Load the model before enabling any scoring controls. If it is unavailable,
# stop safely and explain what the user should do next.
try:
    model, history_scores, features = load_and_validate_model()
except Exception as exc:
    st.title("Transaction Monitor")
    st.error(
        "The anomaly-detection model could not be loaded or validated. "
        "Transaction scoring is unavailable."
    )
    st.warning(f"Technical details: {exc}")
    st.info(
        "Contact the application administrator to restore or verify "
        "`model.joblib`. Do not use this application to evaluate transactions "
        "until the model has been verified."
    )
    st.stop()


def validate_transaction_values(amount, typical, last_hour, gap, age):
    """Return validation messages for one transaction."""
    errors = []

    values = {
        "Transaction amount": amount,
        "Customer typical amount": typical,
        "Transactions in the last hour": last_hour,
        "Minutes since previous transaction": gap,
        "Account age": age,
    }

    for label, value in values.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            continue

        if not np.isfinite(numeric_value):
            errors.append(f"{label} must be a finite number.")

    # Do range checks only after confirming the values can be converted.
    try:
        amount = float(amount)
        typical = float(typical)
        last_hour = float(last_hour)
        gap = float(gap)
        age = float(age)

        if amount <= 0:
            errors.append("Transaction amount must be greater than zero.")
        if typical <= 0:
            errors.append("Customer typical amount must be greater than zero.")
        if last_hour < 0:
            errors.append("Transactions in the last hour cannot be negative.")
        if not last_hour.is_integer():
            errors.append("Transactions in the last hour must be a whole number.")
        if gap < 0:
            errors.append("Minutes since previous transaction cannot be negative.")
        if age < 0:
            errors.append("Account age cannot be negative.")
    except (TypeError, ValueError, OverflowError):
        # The conversion errors above already explain which values are invalid.
        pass

    return errors


def validate_transactions(df):
    """Validate the complete batch before any transaction is scored."""
    errors = []

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        errors.append("Missing required columns: " + ", ".join(missing_columns))
        return errors

    transaction_ids = df["transaction_id"]
    if transaction_ids.isna().any():
        errors.append("One or more transactions are missing a transaction ID.")
    else:
        normalized_ids = transaction_ids.astype(str).str.strip()
        if normalized_ids.eq("").any():
            errors.append("One or more transactions have a blank transaction ID.")
        if normalized_ids.duplicated().any():
            errors.append("Duplicate transaction IDs were found.")

    # Check each numeric field for missing, nonnumeric, infinite, and invalid values.
    converted_columns = {}
    for column in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[column], errors="coerce")
        converted_columns[column] = converted

        if converted.isna().any():
            errors.append(f"`{column}` contains missing or nonnumeric values.")
            continue

        if not np.isfinite(converted.to_numpy(dtype=float)).all():
            errors.append(f"`{column}` contains infinite or otherwise invalid values.")
            continue

        if (converted < 0).any():
            errors.append(f"`{column}` cannot contain negative values.")

    for column in ["amount", "customer_typical_amount"]:
        converted = converted_columns[column]
        if converted.notna().any() and (converted.dropna() <= 0).any():
            errors.append(f"`{column}` must be greater than zero.")

    last_hour = converted_columns["transactions_last_hour"]
    if last_hour.notna().any() and not np.equal(
        last_hour.dropna().to_numpy(dtype=float) % 1, 0
    ).all():
        errors.append("`transactions_last_hour` must contain whole numbers.")

    return errors


def score(amount, typical, last_hour, gap, age):
    """Build the five model features and return the anomaly score."""
    errors = validate_transaction_values(amount, typical, last_hour, gap, age)
    if errors:
        raise ValueError(" ".join(errors))

    row = pd.DataFrame(
        [
            {
                "log_amount": np.log1p(float(amount)),
                "amount_ratio": float(amount) / float(typical),
                "transactions_last_hour": float(last_hour),
                "log_gap": np.log1p(float(gap)),
                "log_age": np.log1p(float(age)),
            }
        ]
    )[features]

    anomaly_score = -model.score_samples(row)[0]

    if not np.isfinite(anomaly_score):
        raise ValueError("The model returned an invalid anomaly score.")

    return float(anomaly_score)


# ---- Main application ----

st.title("Transaction Monitor")
st.write(
    "Each new transaction is scored by Isolation Forest. "
    "If the score is above the cutoff, it is sent for human review. "
    "An anomaly indicates unusual behavior; it is not proof of fraud."
)

pct = st.sidebar.slider(
    "Send this share of transactions to review (%)",
    min_value=1,
    max_value=10,
    value=4,
)
cutoff = float(np.percentile(history_scores, 100 - pct))

st.sidebar.write(f"Score cutoff: **{cutoff:.3f}**")
st.sidebar.caption(
    "The cutoff is set from past transactions: a transaction scoring above it "
    f"is more unusual than the top {pct}% of history."
)

tab1, tab2 = st.tabs(["Check one transaction", "Live stream"])


# ---- Tab 1: manually enter one transaction ----

with tab1:
    st.subheader("Check one transaction")
    c1, c2 = st.columns(2)

    amount = c1.number_input("Amount ($)", min_value=1.0, value=60.0)
    typical = c1.number_input(
        "Customer's typical amount ($)", min_value=1.0, value=50.0
    )
    last_hour = c1.number_input(
        "Transactions in the last hour", min_value=0, value=1, step=1
    )
    gap = c2.number_input(
        "Minutes since previous transaction", min_value=0.0, value=120.0
    )
    age = c2.number_input("Account age (days)", min_value=0, value=700)

    if st.button("Score this transaction"):
        try:
            transaction_score = score(amount, typical, last_hour, gap, age)

            if transaction_score > cutoff:
                st.error(
                    f"REVIEW (score {transaction_score:.3f}, "
                    f"cutoff {cutoff:.3f})"
                )
            else:
                st.success(
                    f"OK (score {transaction_score:.3f}, "
                    f"cutoff {cutoff:.3f})"
                )

            percentile = (history_scores < transaction_score).mean() * 100
            st.write(
                f"This is more unusual than {percentile:.0f}% "
                "of past transactions."
            )
            st.caption(
                "An OK result means the transaction did not exceed the selected "
                "review threshold; it does not guarantee that the transaction is legitimate."
            )

        except Exception as exc:
            st.error("This transaction could not be scored.")
            st.warning(f"Problem: {exc}")
            st.info(
                "Correct the transaction values and try again. "
                "No valid scoring result is available for this transaction."
            )


# ---- Tab 2: process the demonstration transactions one at a time ----

with tab2:
    st.subheader("Live stream")
    st.write(
        "Press the button to process the transactions in `new_transactions.csv` "
        "one at a time."
    )

    speed = st.select_slider(
        "Speed",
        options=["Slow", "Medium", "Fast"],
        value="Medium",
    )
    pause = {"Slow": 0.5, "Medium": 0.15, "Fast": 0.02}[speed]

    if st.button("Start the stream"):
        try:
            stream = pd.read_csv("new_transactions.csv")
        except Exception as exc:
            st.error("The transaction file could not be read.")
            st.warning(f"Technical details: {exc}")
            st.info(
                "Check that `new_transactions.csv` exists in the app repository "
                "and is a valid CSV file, then try again."
            )
            st.stop()

        validation_errors = validate_transactions(stream)

        if validation_errors:
            st.error(
                "Transaction data failed validation. No transactions were scored."
            )
            for error in validation_errors:
                st.write(f"- {error}")
            st.info(
                "Correct the data in `new_transactions.csv`, commit the corrected "
                "file to the repository, and restart the stream. The app validates "
                "the entire file before scoring any transaction."
            )
            st.stop()

        # Convert validated columns to numeric types before processing.
        for column in NUMERIC_COLUMNS:
            stream[column] = pd.to_numeric(stream[column], errors="coerce")

        message_area = st.empty()
        count_area = st.empty()
        st.subheader("Sent to review")
        table_area = st.empty()

        flagged = []
        processed_count = 0
        stream_failed = False

        for index, transaction in stream.iterrows():
            try:
                transaction_score = score(
                    transaction["amount"],
                    transaction["customer_typical_amount"],
                    transaction["transactions_last_hour"],
                    transaction["minutes_since_previous"],
                    transaction["account_age_days"],
                )
            except Exception as exc:
                stream_failed = True
                message_area.error(
                    f"Stream stopped at transaction {transaction['transaction_id']}: "
                    f"{exc}"
                )
                count_area.warning(
                    f"Only {processed_count} of {len(stream)} transactions were "
                    "processed. Results are incomplete and must not be treated "
                    "as a completed review."
                )
                break

            processed_count += 1
            transaction_id = transaction["transaction_id"]
            transaction_amount = transaction["amount"]

            message = (
                f"{transaction_id}: ${transaction_amount:.2f}  "
                f"score {transaction_score:.3f}"
            )

            if transaction_score > cutoff:
                flagged.append(
                    {
                        "id": transaction_id,
                        "amount": transaction_amount,
                        "typical": transaction["customer_typical_amount"],
                        "last_hour": transaction["transactions_last_hour"],
                        "score": round(transaction_score, 3),
                    }
                )
                message_area.error(message + "  ->  REVIEW")
            else:
                message_area.info(message + "  ->  OK")

            count_area.write(
                f"Received **{processed_count}** of **{len(stream)}**. "
                f"Sent to review: **{len(flagged)}**"
            )

            if flagged:
                table_area.dataframe(pd.DataFrame(flagged), hide_index=True)

            time.sleep(pause)

        if not stream_failed and processed_count == len(stream):
            st.success(
                f"Completed. {processed_count} transactions processed; "
                f"{len(flagged)} transactions were sent to review."
            )

            # If the demonstration file contains an answer key, report it only
            # when it is complete and contains valid binary values.
            if "needs_review" in stream.columns:
                answer = pd.to_numeric(stream["needs_review"], errors="coerce")

                if (
                    answer.notna().all()
                    and answer.isin([0, 1]).all()
                ):
                    flagged_ids = {str(item["id"]) for item in flagged}
                    stream_ids = stream["transaction_id"].astype(str)

                    hits = int(
                        (
                            stream_ids.isin(flagged_ids)
                            & answer.astype(int).eq(1)
                        ).sum()
                    )
                    total_needing_review = int(answer.sum())

                    st.write(
                        f"{hits} of {len(flagged)} flagged transactions really "
                        f"needed review. In total, {total_needing_review} "
                        "transactions needed review."
                    )
                else:
                    st.warning(
                        "The optional `needs_review` answer key contains missing "
                        "or invalid values, so the comparison was not calculated."
                    )
