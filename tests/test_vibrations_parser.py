from pathlib import Path

import pytest

from orca_parser import ORCAParser


FREQ_SAMPLE = Path("sample_outs/Freq/F3CNO.out")
USER_RAMAN_SAMPLES = {
    Path(r"C:\Users\henri\OneDrive\Desktop\Aldi.out"): (6, 78),
    Path(r"C:\Users\henri\OneDrive\Desktop\Au10.out"): (7, 23),
    Path(r"C:\Users\henri\OneDrive\Desktop\Au10_Aldi.out"): (8, 136),
    Path(r"C:\Users\henri\OneDrive\Desktop\Ag10.out"): (6, 24),
    Path(r"C:\Users\henri\OneDrive\Desktop\Ag10b_audi.out"): (8, 136),
}


def test_vibrations_parser_extracts_modes_ir_and_thermochemistry():
    data = ORCAParser(FREQ_SAMPLE).parse(sections=["vibrations"])
    vibrations = data["vibrations"]

    assert vibrations["n_modes"] == 18
    assert vibrations["n_vibrations"] == 12
    assert vibrations["n_ir_active"] == 12
    assert vibrations["first_vibration_mode"] == 6
    assert vibrations["near_zero_modes"][0]["mode"] == 0

    mode_15 = next(mode for mode in vibrations["modes"] if mode["mode"] == 15)
    assert mode_15["frequency_cm-1"] == 1244.93
    assert mode_15["ir_intensity_km_mol"] == 340.99
    assert len(mode_15["displacements"]) == 6
    assert mode_15["max_displacement"] > 0.7

    thermo = vibrations["thermochemistry"]
    assert thermo["temperature_K"] == 298.15
    assert thermo["quasi_rrho"] is True
    assert thermo["zero_point_energy_kcal_mol"] == 13.18
    assert thermo["total_correction_kcal_mol"] == 16.49
    assert vibrations["spectra"]["ir"]["default_y_field"] == "epsilon_L_mol_cm"
    assert vibrations["spectra"]["ir"]["peaks"][0]["band_type"] == "fundamental"


def test_vibrations_alias_resolves_to_parser_section():
    data = ORCAParser(FREQ_SAMPLE).parse(sections=["freq"])

    assert "vibrations" in data
    assert data["vibrations"]["ir_spectrum"][0]["mode"] == 6


def test_vibrations_parser_extracts_raman_activity_when_printed(tmp_path):
    source = tmp_path / "raman_freq.out"
    source.write_text(
        """
                                 * O   R   C   A *
Program Version 6.1.0

VIBRATIONAL FREQUENCIES
-----------------------
   0:        12.34 cm**-1
   1:       145.67 cm**-1

RAMAN SPECTRUM
--------------
 Mode    freq       Activity    Depolarization
   1:    145.67     22.50       0.750

ORCA TERMINATED NORMALLY

""",
        encoding="utf-8",
    )

    data = ORCAParser(source).parse(sections=["vibrations"])
    vibrations = data["vibrations"]

    assert vibrations["n_raman_active"] == 1
    assert vibrations["raman_spectrum"][0]["mode"] == 1
    assert vibrations["raman_spectrum"][0]["raman_activity"] == 22.50
    mode_1 = next(mode for mode in vibrations["modes"] if mode["mode"] == 1)
    assert mode_1["raman_activity"] == 22.50
    assert mode_1["raman_activity_A4_amu"] == 22.50
    assert mode_1["raman_depolarization"] == 0.750
    assert vibrations["spectra"]["raman_activity"]["default_y_field"] == "raman_activity_A4_amu"


def test_vibrations_parser_searches_full_tail_for_orca_vibration_count(tmp_path):
    source = tmp_path / "long_freq.out"
    frequency_rows = "\n".join(
        f"{mode:4d}: {float(mode):10.2f} cm**-1"
        for mode in range(100)
    )
    ir_rows = "\n".join(
        f"{mode:3d}: {float(mode):9.2f}   0.000100    0.50  0.000100  ( 0.000000  0.000000  0.000000)"
        for mode in range(8, 100)
    )
    raman_rows = "\n".join(
        f"{mode:3d}: {float(mode):9.2f}      1.000000      0.750000"
        for mode in range(8, 100)
    )
    source.write_text(
        f"""
                                 * O   R   C   A *
Program Version 6.1.0

VIBRATIONAL FREQUENCIES
-----------------------
Scaling factor for frequencies =  1.000000000  (already applied!)
{frequency_rows}

IR SPECTRUM
-----------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
{ir_rows}

RAMAN SPECTRUM
--------------
 Mode    freq (cm**-1)   Activity   Depolarization
-------------------------------------------------------------------
{raman_rows}

The first frequency considered to be a vibration is 8
The total number of vibrations considered is 92

ORCA TERMINATED NORMALLY
""",
        encoding="utf-8",
    )

    vibrations = ORCAParser(source).parse(sections=["vibrations"])["vibrations"]

    assert vibrations["first_vibration_mode"] == 8
    assert vibrations["total_vibrations_considered"] == 92
    assert vibrations["n_vibrations"] == 92
    assert vibrations["n_vibrations_from_modes"] == 92
    mode_8 = next(mode for mode in vibrations["modes"] if mode["mode"] == 8)
    assert mode_8["classification"] == "vibration"


def test_vibrations_parser_extracts_plot_payload_overtones_and_thermo_metadata(tmp_path):
    source = tmp_path / "nearir_thermo.out"
    source.write_text(
        """
                                 * O   R   C   A *
Program Version 6.1.0

VIBRATIONAL FREQUENCIES
-----------------------
   0:         0.00 cm**-1
   1:       100.00 cm**-1
   2:       150.00 cm**-1

IR SPECTRUM
-----------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  1:    100.00   0.001000    5.00  0.001000  ( 0.100000  0.000000  0.000000)
  2:    150.00   0.002000   10.00  0.002000  ( 0.000000  0.100000  0.000000)

OVERTONES AND COMBINATION BANDS
-------------------------------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  1+1:  200.00   0.000100    0.50  0.000010  ( 0.010000  0.000000  0.000000)
  1+2:  250.00   0.000200    1.00  0.000020  ( 0.000000  0.010000  0.000000)

RAMAN SPECTRUM
--------------
 Mode    freq (cm**-1)   Activity   Depolarization
-------------------------------------------------------------------
   1:       100.00      3.500000      0.250000
   2:       150.00      4.500000      0.750000

The first frequency considered to be a vibration is 1
The total number of vibrations considered is 2

THERMOCHEMISTRY AT 298.15K
--------------------------
Temperature         ...   298.15 K
Pressure            ...     1.00 atm
Total Mass          ...    18.00 AMU
Quasi RRHO          ...     True
Cut-Off Frequency   ...     1.00 cm^-1

Throughout the following assumptions are being made:
  (1) The electronic state is orbitally nondegenerate
  (2) All vibrations are strictly harmonic

Summary of contributions to the inner energy U:
Electronic energy                ...     -76.00000000 Eh
Zero point energy                ...       0.01000000 Eh       6.28 kcal/mol

Note: Rotational entropy computed according to Herzberg
Point Group:  C1, Symmetry Number:   1
Rotational constants in cm-1:     1.000000     2.000000     3.000000

Vibrational entropy computed according to the QRRHO of S. Grimme
Chem.Eur.J. 2012 18 9955 using a reference frequency of 100.0 cm-1

|  sn= 1 | S(rot)=       0.00100000 Eh      0.63 kcal/mol|
|  Dinfh | S(rot)=       0.00200000 Eh      1.26 kcal/mol|

Final Gibbs free energy         ...     -75.99000000 Eh
G-E(el)                           ...       0.01000000 Eh       6.28 kcal/mol

ORCA TERMINATED NORMALLY
""",
        encoding="utf-8",
    )

    vibrations = ORCAParser(source).parse(sections=["vibrations"])["vibrations"]
    thermo = vibrations["thermochemistry"]

    assert vibrations["n_vibrations"] == 2
    assert len(vibrations["ir_overtone_combination_bands"]) == 2
    assert vibrations["ir_overtone_combination_bands"][0]["band_type"] == "overtone"
    assert vibrations["ir_overtone_combination_bands"][1]["band_type"] == "combination"
    assert len(vibrations["spectra"]["ir"]["peaks"]) == 4
    assert vibrations["spectra"]["ir"]["overtone_combination_count"] == 2
    assert thermo["pressure_atm"] == 1.0
    assert thermo["total_mass_amu"] == 18.0
    assert thermo["cut_off_frequency_cm_1"] == 1.0
    assert thermo["point_group"] == "C1"
    assert thermo["symmetry_number"] == 1
    assert thermo["rotational_constants_cm_1"] == [1.0, 2.0, 3.0]
    assert thermo["qrrho_reference_frequency_cm_1"] == 100.0
    assert thermo["gibbs_minus_electronic_energy_Eh"] == 0.01
    assert len(thermo["assumptions"]) == 2
    assert len(thermo["rotational_entropy_alternatives"]) == 2


@pytest.mark.skipif(
    not all(path.exists() for path in USER_RAMAN_SAMPLES),
    reason="User-supplied Raman sample outputs are not available on this machine.",
)
def test_user_raman_samples_follow_printed_orca_vibration_count_contract():
    for path, (first_vibration, total_vibrations) in USER_RAMAN_SAMPLES.items():
        vibrations = ORCAParser(path).parse(sections=["vibrations"])["vibrations"]

        assert vibrations["first_vibration_mode"] == first_vibration
        assert vibrations["total_vibrations_considered"] == total_vibrations
        assert vibrations["n_vibrations"] == total_vibrations
        assert vibrations["n_vibrations_from_modes"] == total_vibrations
        assert len(vibrations["ir_spectrum"]) == total_vibrations
        assert len(vibrations["raman_spectrum"]) == total_vibrations
        assert len(vibrations["spectra"]["ir"]["peaks"]) == total_vibrations
