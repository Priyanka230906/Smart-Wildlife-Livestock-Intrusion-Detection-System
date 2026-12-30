import mysql.connector
c = mysql.connector.connect(host="127.0.0.1", port=3306, user="root", password="",
                            database="smart_farm_protection")
cur = c.cursor()
cur.execute("SHOW TABLES")
tables = [t[0] for t in cur.fetchall()]
print("Tables:", tables)
for t in tables:
    cur.execute(f"SHOW COLUMNS FROM {t}")
    print(t, "->", [col[0] for col in cur.fetchall()])
try:
    cur.execute("INSERT INTO users (full_name,email,phone,password_hash,created_at) "
                "VALUES ('test','test@test.com','1','x',NOW())")
    c.rollback()
    print("Test insert: OK")
except Exception as e:
    print("Test insert ERROR:", e)