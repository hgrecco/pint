from __future__ import annotations

import sys

import pytest

from pint import pint_convert
from pint.testsuite import helpers


def run(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["pint-convert", *args])
    pint_convert.main()
    return capsys.readouterr().out.strip()


def test_convert(monkeypatch, capsys):
    assert run(monkeypatch, capsys, "Eh", "eV") == "1 hartree = 27.211386246 eV"
    assert run(monkeypatch, capsys, "225lb") == "225 pound = 102.05828325 kg"


@helpers.requires_uncertainties
@helpers.requires_numpy
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (("-p", "20", "Eh", "eV"), "1 hartree = 27.211386245981(30) eV"),
        (
            ("-p", "20", "-u", "4", "Eh", "eV"),
            "1 hartree = 27.21138624598103(2976) eV",
        ),
        (("--sys", "atomic", "m_p"), "1 proton_mass = 1836.15267342(3) m_e"),
        (("--sys", "atomic", "-C", "m_p"), "1 proton_mass = 1836.15267342(80) m_e"),
        (("m_e",), "1 electron_mass = 9.1093837139(28)e-31 kg"),
        (("Xu_Cu",), "1 x_unit_Cu = 1.00207697(28)e-13 m"),
        # uncertainty below the requested precision is not shown
        (("Eh", "eV"), "1 hartree = 27.211386246 eV"),
        # no measured constant involved
        (("225lb",), "225 pound = 102.05828325 kg"),
    ],
)
def test_convert_with_uncertainties(monkeypatch, capsys, args, expected):
    assert run(monkeypatch, capsys, "-U", *args) == expected
