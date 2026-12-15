-- Analytical range query returning a medium result set (~200 rows, ~22 KB)
\set a random(1, 100000 * :scale - 300)
SELECT aid, bid, abalance, filler FROM pgbench_accounts WHERE aid BETWEEN :a AND :a + 200;
