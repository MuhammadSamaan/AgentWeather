"""Helpers for connecting to Hopsworks and reading/writing feature groups."""

import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()

RAW_FG_NAME = "weather_raw"
RAW_FG_VERSION = 1


def get_feature_store():
    """Log in to Hopsworks using the credentials in .env and return the feature store."""
    project = hopsworks.login(
        project=os.environ["HOPSWORKS_PROJECT"],
        host=os.environ["HOPSWORKS_HOST"],
        port=443,
        api_key_value=os.environ["HOPSWORKS_API_KEY"],
    )
    return project.get_feature_store()


def get_raw_feature_group(fs):
    """Get (or create on first use) the feature group holding raw hourly observations."""
    return fs.get_or_create_feature_group(
        name=RAW_FG_NAME,
        version=RAW_FG_VERSION,
        description="Raw hourly weather and air-quality observations for Karachi (UTC).",
        primary_key=["city", "time"],
        event_time="time",
        online_enabled=False,
        time_travel_format="HUDI",
    )


def insert_raw(df):
    """Insert (upsert) raw observations. Rows with the same city+time are not duplicated.

    All numeric columns are cast to float64 so the feature-group schema stays
    stable even when a column contains missing values in some batches.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].astype("float64")

    fs = get_feature_store()
    fg = get_raw_feature_group(fs)
    fg.insert(df, write_options={"wait_for_job": True})
    return fg