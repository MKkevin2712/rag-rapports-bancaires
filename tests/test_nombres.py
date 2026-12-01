"""Tests de la lecture des nombres (séances 5 et 7)."""
from rag_rapports_bancaires.nombres import chiffres_non_verifies, contient_valeur, egal, nombres


def test_nombres_a_la_francaise():
    texte = "Le PNB s'élève à 51 223 M€ (48 831 M€ en 2024), le ratio CET1 à 12,6 % et le BPA à 10.29 €."
    assert nombres(texte) == [51223, 48831, 2024, 12.6, 10.29]


def test_espaces_insecables():
    assert nombres("13,5 % et 1 477 M€") == [13.5, 1477]


def test_egal_pourcentages():
    assert egal(12.6, 12.6, "%")
    assert egal(12.60, 12.6, "%")
    assert not egal(12.3, 12.6, "%")


def test_egal_millions_et_milliards():
    assert egal(51223, 51223)
    assert egal(51.2, 51223)  # 51,2 Md€ = 51 223 M€ à l'arrondi près
    assert not egal(48831, 51223)


def test_contient_valeur():
    assert contient_valeur("Le produit net bancaire atteint 51,2 milliards d'euros [1].", 51223, "M€")
    assert contient_valeur("Le ratio CET1 s'établit à 12,6 % [2].", 12.6, "%")
    assert not contient_valeur("Le ratio CET1 s'établit à 12,9 % [2].", 12.6, "%")


def test_chiffres_non_verifies():
    extraits = ["Le ratio CET1 s'élève à 12,6 % au 31 décembre 2025.", "Le PNB atteint 51 223 millions d'euros."]
    # Les chiffres présents dans les extraits, les renvois [1] et les années ne sont pas signalés
    assert chiffres_non_verifies("Le CET1 est de 12,6 % [1] et le PNB de 51 223 M€ [2] en 2025.", extraits) == []
    # Un chiffre inventé est signalé
    assert chiffres_non_verifies("Le CET1 est de 13,4 % [1].", extraits) == ["13,4"]
