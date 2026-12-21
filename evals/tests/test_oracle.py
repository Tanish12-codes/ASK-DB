"""Tests for the SQLite -> Postgres gold-SQL translation used by the oracle."""

from evals.oracle import translate

TYPES = {
    "schools": {"cdscode": "text", "doc": "text", "soc": "text", "school": "text", "county": "text"},
    "frpm": {"cdscode": "text", "academic year": "text", "enrollment (k-12)": "double precision"},
    "cards": {"uuid": "text", "frameversion": "text", "hascontentwarning": "bigint"},
    "examination": {"id": "bigint", "examination date": "text"},
    "patient": {"id": "bigint", "first date": "text", "admission": "text"},
    "disp": {"type": "text", "account_id": "bigint"},
}


def test_names_are_lowercased():
    assert translate("SELECT T1.`Enrollment (K-12)` FROM frpm AS T1") == 'SELECT t1."enrollment (k-12)" FROM frpm AS t1'


def test_number_compared_to_text_column_becomes_text():
    sql = translate("SELECT School FROM schools WHERE DOC = 31", TYPES)
    assert "doc = '31'" in sql


def test_text_affinity_with_qualified_column_and_reversed_operands():
    sql = translate("SELECT 1 FROM schools AS T2 WHERE 69 = T2.SOC", TYPES)
    assert "'69' = t2.soc" in sql


def test_numeric_column_keeps_numeric_literal():
    sql = translate("SELECT 1 FROM cards WHERE frameVersion = 1997 AND hasContentWarning = 1", TYPES)
    assert "frameversion = '1997'" in sql and "hascontentwarning = 1" in sql


def test_between_and_in_on_text_column():
    sql = translate("SELECT 1 FROM frpm WHERE `Academic Year` BETWEEN 2014 AND 2015", TYPES)
    assert "BETWEEN '2014' AND '2015'" in sql
    assert "IN ('1', '2')" in translate("SELECT 1 FROM schools WHERE DOC IN (1, 2)", TYPES)


def test_boolean_inside_sum_is_cast_to_int():
    sql = translate("SELECT SUM(type = 'OWNER'), SUM(type = 'DISPONENT') FROM disp", TYPES)
    assert sql.count("CAST(") == 2 and "AS INT)" in sql


def test_count_of_boolean_is_left_alone():
    assert "CAST" not in translate("SELECT COUNT(type = 'OWNER') FROM disp", TYPES)


def test_formatted_dates_in_arithmetic_are_numbers():
    sql = translate(
        "SELECT 1 FROM Patient AS T1 JOIN Examination AS T2 ON T1.ID = T2.ID "
        "WHERE STRFTIME('%Y', T2.`Examination Date`) - STRFTIME('%Y', T1.`First Date`) >= 1",
        TYPES,
    )
    assert sql.count("AS DOUBLE PRECISION)") == 2


def test_loose_group_by_column_is_wrapped_in_min():
    sql = translate("SELECT t.name, COUNT(*) FROM team AS t GROUP BY t.id ORDER BY COUNT(*) DESC")
    assert sql.startswith("SELECT MIN(t.name) AS name, COUNT(*)")


def test_grouped_column_is_not_wrapped():
    sql = translate("SELECT county, COUNT(*) FROM schools GROUP BY County", TYPES)
    assert "MIN(" not in sql


def test_unknown_types_leave_literals_alone():
    assert "doc = 31" in translate("SELECT 1 FROM schools WHERE DOC = 31")
