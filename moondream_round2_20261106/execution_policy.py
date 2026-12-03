"""Explicit user scope amendments; never rewrite historical benchmark evidence."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICY = HERE / 'execution_scope_amendment.json'


def policy(path=POLICY):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def exclusion(config, path=POLICY):
    for item in policy(path).get('excluded_future_routes', []):
        if config.get('id') == item['ability_config_id']:
            return item
        if (config.get('engine') == 'box_native' and
                config.get('key') == item['native_key'] and
                config.get('profile', 'cpu') == 'cpu'):
            return item
    return None


def expected_configs(matrix, suite):
    # Core was completed before pruning: all 13 original configurations remain
    # required there. Only future suites use the amended 12-route matrix.
    return matrix.get('historical_runnable', matrix['runnable']) if suite == 'core' else matrix['runnable']
