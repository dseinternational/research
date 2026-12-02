# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

from importlib.metadata import version
from typing import Literal, overload

import pandas as pd

from dse_research_utils.console.sections import section_header
from dse_research_utils.console.tables import print_key_value_table


def get_package_version(pkg_name: str) -> str:
    try:
        return version(pkg_name)
    except Exception:
        return "Not found"


@overload
def get_package_versions(pkg_names: list[str], as_dataframe: Literal[False] = False) -> dict[str, str]: ...
@overload
def get_package_versions(pkg_names: list[str], as_dataframe: Literal[True]) -> pd.DataFrame: ...
@overload
def get_package_versions(pkg_names: list[str], as_dataframe: bool) -> dict[str, str] | pd.DataFrame: ...
def get_package_versions(pkg_names: list[str], as_dataframe: bool = False) -> dict[str, str] | pd.DataFrame:
    versions: dict[str, str] = {}
    for pkg in pkg_names:
        versions[pkg] = get_package_version(pkg)
    if as_dataframe:
        return pd.DataFrame.from_dict(versions, orient="index", columns=["version"])
    return versions


def report_package_versions(pkg_names: list[str]) -> None:
    versions = get_package_versions(pkg_names)
    section_header("Package Versions")
    print_key_value_table(versions, key_header="Package", value_header="Version")
