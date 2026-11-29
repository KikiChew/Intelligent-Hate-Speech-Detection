import unittest
from .slang import normalize_slang


class RobustMultilingualNormalizationTests(unittest.TestCase):
    def test_english_user_case(self):
        result = normalize_slang('fuckassss u definitely noob fr')
        self.assertEqual(result, 'fuck ass you definitely noob for real')

    def test_english_elongation(self):
        self.assertEqual(normalize_slang('fuuuuck u'), 'fuck you')
        self.assertEqual(normalize_slang('shiiiiit this is bad'), 'shit this is bad')

    def test_english_masked_and_leetspeak(self):
        self.assertEqual(normalize_slang('f*ck this'), 'fuck this')
        self.assertEqual(normalize_slang('f.u.c.k this'), 'fuck this')
        self.assertEqual(normalize_slang('b!tch please'), 'bitch please')
        self.assertEqual(normalize_slang('dumbfuck'), 'dumb fuck')

    def test_multilingual_masked_profanity(self):
        # b*bi -> babi pig bastard, sial -> sial damn bastard, kau -> you
        self.assertEqual(normalize_slang('b*bi sial lah kau'), 'babi pig bastard sial damn bastard lah you')
        self.assertEqual(normalize_slang('pergi m*mpus lah'), 'pergi mampus drop dead lah')
        self.assertEqual(normalize_slang('p*ndek betol'), 'pundek bastard asshole betol')

    def test_multilingual_elongation(self):
        self.assertEqual(normalize_slang('babiiii sialllll betul kau ni'), 'babi pig bastard sial damn bastard betul you ni')
        self.assertEqual(normalize_slang('bodooooh betul'), 'bodoh stupid idiot betul')

    def test_multilingual_leetspeak(self):
        self.assertEqual(normalize_slang('b4bi kau'), 'babi pig bastard you')
        self.assertEqual(normalize_slang('b0doh siaaal'), 'bodoh stupid idiot sial damn bastard')
        self.assertEqual(normalize_slang('4njing betul'), 'anjing dog bastard betul')

    def test_manglish_slang_and_compounds(self):
        self.assertEqual(normalize_slang('wei cb stfu lah'), 'wei cibai babi cunt bitch shut the fuck up lah')
        self.assertEqual(normalize_slang('sohai betul'), 'sohai foolish idiot bastard betul')
        self.assertEqual(normalize_slang('pukimak kau'), 'pukimak cunt bitch motherfucker you')

    def test_bahasa_rojak_sms_particles(self):
        self.assertEqual(normalize_slang('xde otak ke'), 'tak ada otak ke')
        self.assertEqual(normalize_slang('menyusahkan org'), 'menyusahkan orang')

    def test_malay_words_not_corrupted(self):
        # 'nak' and 'ni' must not be expanded to 'nursing at keyboard' or 'no idea'
        result = normalize_slang('aku nak tolong kau ni')
        self.assertEqual(result, 'aku nak tolong you ni')


if __name__ == '__main__':
    unittest.main()
