import unittest

from src.edualign.bm25 import question_to_text
from src.edualign.question_struct import enrich_question


class TestQuestionStruct(unittest.TestCase):
    def test_assertion_reason_strips_boilerplate_options_from_search_text(self):
        q = {
            "exam_name": "TNPSC Group I Prelims",
            "exam_year": 2026,
            "subject": "History",
            "question_number": 14,
            "question_text": (
                "Reason and Assertion Type.\n"
                "Assertion [A]:\tOn April 8, 1929 C.E. revolutionaries Bhagat Singh and\n"
                "\t\t\tBatukeshwar Dutt threw bombs into the Central Legislative Assembly.\n"
                "Reason [R]\tBhagat Singh and B.K. Dutt were against the passage of the Public Safety Bill.\n"
                "[A] is true but [R] is false"
            ),
            "options": {
                "A": "Both [A] and [R] are true and [R] is the correct explanation of [A]",
                "B": "[A] is true but [R] is false",
                "C": "[A] is false, [R] is true",
                "D": "Both [A] and [R] are true, but [R] is not the correct explanation of [A]",
                "E": "Answer not known",
            },
        }
        enriched = enrich_question(q)
        self.assertEqual(enriched["question_type"], "assertion_reason")
        self.assertEqual(enriched["structured_stem"]["kind"], "assertion_reason")
        self.assertIn("Bhagat Singh", enriched["structured_stem"]["assertion"])
        self.assertIn("Public Safety Bill", enriched["structured_stem"]["reason"])
        self.assertNotIn("[A] is true", enriched["structured_stem"]["reason"])

        st = question_to_text(enriched)
        self.assertIn("Bhagat Singh", st)
        self.assertIn("Public Safety Bill", st)
        self.assertNotIn("correct explanation", st)
        self.assertNotIn("Answer not known", st)

    def test_match_handles_wrapped_left_and_right_columns_and_excludes_codes(self):
        q = {
            "exam_name": "TNPSC Group I Prelims",
            "exam_year": 2026,
            "subject": "Polity",
            "question_number": 125,
            "question_text": (
                "Match the following :\n"
                "(a)Union of India Vs Naveen Jindal 1. Reservation in\n"
                "promotion for\n"
                "SC/ST's\n"
                "b)Prakash Singh Vs Union of India 2. Women entry into\n"
                "Sabarimala Temple\n"
                "c) M. Nagaraj Vs Union of India    3. Right to fly the\n"
                "National flag\n"
                "(d) Indian Young Lawyers Assn. Vs    4. Police Reforms\n"
                "State of Kerala\n"
                "(a) (b) (c) (d)"
            ),
            "options": {
                "A": "3 4 1 2",
                "B": "2 4 1 3",
                "C": "4 2 1 3",
                "D": "1 4 3 2",
                "E": "Answer not known",
            },
        }
        enriched = enrich_question(q)
        self.assertEqual(enriched["question_type"], "match")
        rows = enriched["structured_stem"]["rows"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["left"], "(a) Union of India Vs Naveen Jindal")
        self.assertEqual(rows[0]["right"], "1. Reservation in promotion for SC/ST's")
        self.assertEqual(rows[3]["left"], "(d) Indian Young Lawyers Assn. Vs State of Kerala")
        self.assertEqual(rows[3]["right"], "4. Police Reforms")

        st = question_to_text(enriched)
        self.assertIn("Naveen Jindal", st)
        self.assertIn("Police Reforms", st)
        self.assertNotIn("3 4 1 2", st)
        self.assertNotIn("Answer not known", st)

    def test_statement_excludes_index_options_and_keeps_domain_mcq_options(self):
        stmt_q = {
            "question_text": "Consider the statements:\n(i) Satyagraha emphasised truth.\n(ii) Rowlatt Act was passed in 1919.",
            "options": {
                "A": "(i) only",
                "B": "(ii) only",
                "C": "(i) and (ii)",
                "D": "Neither (i) nor (ii)",
                "E": "Answer not known",
            },
        }
        e_stmt = enrich_question(stmt_q)
        self.assertEqual(e_stmt["question_type"], "statement")
        self.assertNotIn("only", question_to_text(e_stmt).lower())

        mcq_q = {
            "question_text": "Who started the Self-Respect Movement?",
            "options": {
                "A": "Periyar E.V. Ramasamy",
                "B": "C.N. Annadurai",
                "C": "K. Kamaraj",
                "D": "Rajagopalachari",
                "E": "Answer not known",
            },
        }
        e_mcq = enrich_question(mcq_q)
        self.assertEqual(e_mcq["question_type"], "mcq")
        self.assertIn("Periyar E.V. Ramasamy", question_to_text(e_mcq))
        self.assertNotIn("Answer not known", question_to_text(e_mcq))

    def test_inline_numbered_pairs_become_match_table(self):
        q = {
            "question_text": (
                "Choose the right matches in the following pairs : "
                "(1) Commensalism - One population benefits but second one is neither benefited nor affected. "
                "(2) Mutualism - Two populations living together but neither affects nor benefits. "
                "(3) Amensalism - One population prey on another at all times. "
                "(4) Competition - Populations are not affecting directly but fight for resources."
            ),
            "options": {
                "A": "(2) and (3) are correct",
                "B": "(1) and (3) are correct",
                "C": "(1) and (4) are correct",
                "D": "(3) and (4) are correct",
                "E": "Answer not known",
            },
        }
        enriched = enrich_question(q)
        self.assertEqual(enriched["question_type"], "match")
        rows = enriched["structured_stem"]["rows"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["left"], "(1) Commensalism")
        self.assertIn("One population benefits", rows[0]["right"])
        self.assertEqual(rows[3]["left"], "(4) Competition")

    def test_extract_question_subitems_all_multipart_types(self):
        from src.edualign.question_struct import extract_question_subitems

        ar = enrich_question(
            {
                "question_text": "Assertion [A]: Hydrogel melts under pressure.\nReason [R]: It reforms quickly.",
                "options": {"A": "[A] is true", "E": "Answer not known"},
            }
        )
        ar_items = extract_question_subitems(ar)
        self.assertEqual([x["label"] for x in ar_items], ["Assertion [A]", "Reason [R]"])

        order_q = enrich_question(
            {
                "question_text": "Arrange:\n(1) Vellore Mutiny\n(2) Sepoy Mutiny\n(3) Civil Disobedience",
                "options": {"A": "(1), (2), (3)", "B": "(2), (1), (3)", "C": "(3), (2), (1)", "D": "(1), (3), (2)"},
            }
        )
        order_items = extract_question_subitems(order_q)
        self.assertEqual(len(order_items), 3)
        self.assertEqual(order_items[0]["label"], "(1)")
        self.assertIn("Vellore Mutiny", order_items[0]["text"])

    def test_resolve_exam_category_and_matching(self):
        from src.edualign.question_struct import question_matches_exam, resolve_exam_category

        self.assertEqual(resolve_exam_category({"exam_name": "TNPSC Group I Prelims"}), "TNPSC")
        self.assertEqual(resolve_exam_category({"exam_name": "UPSC CSE Prelims"}), "UPSC")
        self.assertEqual(resolve_exam_category({"exam_name": "GATE CS"}), "GATE")
        self.assertEqual(resolve_exam_category({"exam_name": "JEE Main"}), "JEE")
        self.assertEqual(resolve_exam_category({"exam_name": "NEET UG"}), "NEET")

        q = {"exam_name": "TNPSC Group IV"}
        self.assertTrue(question_matches_exam(q, None))
        self.assertTrue(question_matches_exam(q, "TNPSC"))
        self.assertTrue(question_matches_exam(q, "TNPSC Group IV"))
        self.assertFalse(question_matches_exam(q, "UPSC"))


if __name__ == "__main__":
    unittest.main()
