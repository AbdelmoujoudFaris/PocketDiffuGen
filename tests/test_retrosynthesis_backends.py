import pytest

from pocketdiffugen.synthesis.retrosynthesis import (
    ASKCOSEngine,
    IBMRXNEngine,
    RetrosynthesisBackendUnavailable,
)


def test_ibm_rxn_requires_api_key():
    engine = IBMRXNEngine()
    with pytest.raises(RetrosynthesisBackendUnavailable, match="API key"):
        engine.plan("CCO")


def test_askcos_requires_host():
    engine = ASKCOSEngine()
    with pytest.raises(RetrosynthesisBackendUnavailable, match="host"):
        engine.plan("CCO")
