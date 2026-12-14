import unittest

from database.sql_guard import UnsafeSQLError, validate_select_only


class SelectOnlyGuardTest(unittest.TestCase):
    def test_accepts_select_and_cte(self):
        for sql in (
            "SELECT COUNT(*) FROM orders",
            "select * from orders where order_status ILIKE '%huỷ%' LIMIT 10;",
            "WITH t AS (SELECT customer_code FROM orders) SELECT * FROM t",
            "SELECT * FROM orders WHERE note ILIKE '%update; drop table%'",  # keywords inside a literal
            "-- top customers\nSELECT customer_code FROM orders",
        ):
            self.assertTrue(validate_select_only(sql).lower().lstrip().startswith(("select", "with")))

    def test_strips_trailing_semicolon(self):
        self.assertEqual(validate_select_only("SELECT 1;"), "SELECT 1")

    def test_rejects_writes_and_ddl(self):
        for sql in (
            "DELETE FROM orders",
            "UPDATE orders SET order_status = 'x'",
            "DROP TABLE orders",
            "INSERT INTO orders VALUES (1)",
            "TRUNCATE orders",
            "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
            "SELECT * FROM orders FOR UPDATE",
        ):
            with self.assertRaises(UnsafeSQLError, msg=sql):
                validate_select_only(sql)

    def test_rejects_stacked_statements(self):
        with self.assertRaises(UnsafeSQLError):
            validate_select_only("SELECT 1; DROP TABLE orders")
        with self.assertRaises(UnsafeSQLError):
            validate_select_only("SELECT 1; SELECT 2")

    def test_rejects_empty(self):
        with self.assertRaises(UnsafeSQLError):
            validate_select_only("  ;  -- nothing")


if __name__ == "__main__":
    unittest.main()
