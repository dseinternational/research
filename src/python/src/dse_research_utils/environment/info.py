# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Module for gathering and reporting environment information.
"""

import platform
import sys
from typing import Any, Literal, overload

import pandas as pd
import psutil

from dse_research_utils.console.sections import section_header
from dse_research_utils.console.tables import print_key_value_table


def get_execution_context() -> str:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return "script"

        shell = ip.__class__.__name__
        if shell == "ZMQInteractiveShell":
            return "jupyter"
        if shell == "TerminalInteractiveShell":
            return "ipython"
        return "interactive-other"
    except Exception:
        return "script"


@overload
def get_environment_info(as_dataframe: Literal[False] = False) -> dict[str, Any]: ...
@overload
def get_environment_info(as_dataframe: Literal[True]) -> pd.DataFrame: ...
@overload
def get_environment_info(as_dataframe: bool) -> dict[str, Any] | pd.DataFrame: ...
def get_environment_info(as_dataframe: bool = False) -> dict[str, Any] | pd.DataFrame:
    vm = psutil.virtual_memory()
    environment = {
        "platform": platform.platform(),
        "platform_version": platform.version(),
        "architecture": platform.architecture(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "memory_total_gb": int(round(vm.total / 1024 / 1024 / 1024, 0)),
        "python": sys.version,
        "execution_context": get_execution_context(),
    }
    if as_dataframe:
        df = pd.DataFrame(list(environment.items()), columns=["name", "value"])
        return df
    return environment


def report_environment_info() -> None:
    environment = get_environment_info()
    section_header("Environment")
    print_key_value_table(environment, key_header="Field", value_header="Value")
