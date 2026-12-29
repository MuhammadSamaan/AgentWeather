import os
import warnings
import hopsworks
from dotenv import load_dotenv

load_dotenv()

RAW_FG_NAME = "weather_raw"
RAW_FG_VERSION = 1


def get_feature_store():
    project = hopsworks.login(
        project=os.environ["HOPSWORKS_PROJECT"],
        host=os.environ["HOPSWORKS_HOST"],
        port=443,
        api_key_value=os.environ["HOPSWORKS_API_KEY"],
    )
    return project.get_feature_store()


def get_raw_feature_group(fs):
    return fs.get_or_create_feature_group(
        name=RAW_FG_NAME,
        version=RAW_FG_VERSION,
        description="Raw hourly weather and air-quality observations for Karachi (UTC).",
        primary_key=["city", "time"],
        event_time="time",
        online_enabled=False,
        time_travel_format="HUDI",
    )

def insert_checked(fg, df, name, wait=True):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fg.insert(df, write_options={"wait_for_job": wait})
    for item in caught:
        if "already running" in str(item.message):
            raise RuntimeError(
                f"{name}: the materialization job is already running (possibly stuck), so "
                "new rows were not written to the offline store. Stop the stuck execution "
                "in the Hopsworks Jobs page and run again.")


def insert_raw(df):
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].astype("float64")

    fs = get_feature_store()
    fg = get_raw_feature_group(fs)
    insert_checked(fg, df, "weather_raw")
    return fg