"""
Tests unitaires pour le module example.py du projet Rosetta Stone.

Ce module contient les tests pour la fonction string_to_lower qui convertit
une chaîne de caractères en minuscules après avoir supprimé les espaces
en début et fin.
"""

import unittest
from rosetta.example import string_to_lower


class TestStringToLower(unittest.TestCase):
    """Classe de tests pour la fonction string_to_lower."""

    def test_basic_lowercase_conversion(self):
        """Test de conversion basique en minuscules."""
        result = string_to_lower("HELLO WORLD")
        self.assertEqual(result, "hello world")

    def test_mixed_case_conversion(self):
        """Test avec un mélange de majuscules et minuscules."""
        result = string_to_lower("HeLLo WoRLd")
        self.assertEqual(result, "hello world")

    def test_already_lowercase(self):
        """Test avec une chaîne déjà en minuscules."""
        result = string_to_lower("hello world")
        self.assertEqual(result, "hello world")

    def test_strip_leading_whitespace(self):
        """Test de suppression des espaces en début."""
        result = string_to_lower("  HELLO WORLD")
        self.assertEqual(result, "hello world")

    def test_strip_trailing_whitespace(self):
        """Test de suppression des espaces en fin."""
        result = string_to_lower("HELLO WORLD  ")
        self.assertEqual(result, "hello world")

    def test_strip_both_sides_whitespace(self):
        """Test de suppression des espaces des deux côtés."""
        result = string_to_lower("  HELLO WORLD  ")
        self.assertEqual(result, "hello world")

    def test_strip_tabs_and_newlines(self):
        """Test de suppression des tabulations et retours à la ligne."""
        result = string_to_lower("\t\nHELLO WORLD\n\t")
        self.assertEqual(result, "hello world")

    def test_empty_string(self):
        """Test avec une chaîne vide."""
        result = string_to_lower("")
        self.assertEqual(result, "")

    def test_only_whitespace(self):
        """Test avec seulement des espaces."""
        result = string_to_lower("   ")
        self.assertEqual(result, "")

    def test_single_character(self):
        """Test avec un seul caractère."""
        result = string_to_lower("A")
        self.assertEqual(result, "a")

    def test_numbers_and_special_chars(self):
        """Test avec des chiffres et caractères spéciaux."""
        result = string_to_lower("  HELLO123!@# WORLD  ")
        self.assertEqual(result, "hello123!@# world")

    def test_unicode_characters(self):
        """Test avec des caractères Unicode (accents français)."""
        result = string_to_lower("  HÉLLO WÖRLD  ")
        self.assertEqual(result, "héllo wörld")

    def test_french_text(self):
        """Test avec du texte français (pertinent pour le projet de traduction)."""
        result = string_to_lower("  BONJOUR LE MONDE  ")
        self.assertEqual(result, "bonjour le monde")

    def test_type_annotation_compliance(self):
        """Test que la fonction respecte les annotations de type."""
        # Test que la fonction accepte bien une string et retourne une string
        input_string = "TEST"
        result = string_to_lower(input_string)
        self.assertIsInstance(result, str)
        self.assertIsInstance(input_string, str)


class TestStringToLowerEdgeCases(unittest.TestCase):
    """Tests pour les cas limites de la fonction string_to_lower."""

    def test_very_long_string(self):
        """Test avec une très longue chaîne."""
        long_string = "A" * 1000 + "   "
        result = string_to_lower(long_string)
        expected = "a" * 1000
        self.assertEqual(result, expected)

    def test_only_uppercase(self):
        """Test avec seulement des majuscules."""
        result = string_to_lower("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.assertEqual(result, "abcdefghijklmnopqrstuvwxyz")

    def test_mixed_whitespace_types(self):
        """Test avec différents types d'espaces."""
        # Espaces, tabulations, retours à la ligne, espaces insécables
        result = string_to_lower(" \t\n\r\v\f HELLO \t\n\r\v\f ")
        self.assertEqual(result, "hello")


if __name__ == "__main__":
    # Configuration pour un affichage détaillé des tests
    unittest.main(verbosity=2)
