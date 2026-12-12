/*
2. Select these columns, in this order: subscriber_id, name, city, monthly_charges_inr.
3. Query subscribers.
4. Filter city to Delhi or Pune using IN.
5. Filter charges from 600 through 900, inclusive, using BETWEEN.
6. Filter names beginning with uppercase A using LIKE.
7. Sort by charges descending; use subscriber_id ascending as the deterministic tie-break.
8. Return positions 6–15: LIMIT 10 with OFFSET 5.
*/
-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr from subscribers WHERE city IN ('Delhi','Pune') AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%' ORDER BY monthly_charges_inr DESC, subscriber_id ASC LIMIT 10 OFFSET 5

/*
1. Start from plans and INNER JOIN subscribers on plan_id.
◦  This intentionally excludes the retired plan with no subscribers; that plan belongs in q03.
2. Select exactly four output columns, in this order:
◦  plan_id
◦  subscriber count, aliased subscribers
◦  average monthly charges, aliased avg_charges_inr
◦  churn rate percentage, aliased churn_rate_pct
3. Group at the plan level using GROUP BY p.plan_id.
4. Use:
◦  COUNT(s.subscriber_id) for the subscriber count.
◦  AVG(s.monthly_charges_inr) for average charges.
◦  SUM(s.churned) as the churner numerator.
5. Calculate churn rate as a percentage, not a proportion:
◦  multiply by 100.0 before dividing;
◦  use 100.0, not 100, so SQLite does real-number division rather than integer truncation.
6. Round displayed decimal outputs to two places for readable CSV results.
7. Add ORDER BY p.plan_id for deterministic output.
*/
-- name: q02_plan_summary
SELECT p.plan_id, count(s.subscriber_id) as subscribers, round(AVG(s.monthly_charges_inr),2) as avg_charges_inr, round((SUM(s.churned)*100.0) / count(s.subscriber_id), 2) as churn_rate_pct FROM plans p INNER JOIN subscribers s ON p.plan_id = s.plan_id GROUP BY p.plan_id ORDER BY p.plan_id;


/*
2. Start from plans as the left-side table.
3. LEFT JOIN subscribers using matching plan_id.
4. Select exactly:
◦  p.plan_id
◦  p.plan_name
◦  a subscriber count aliased subscribers
5. Use COUNT(s.subscriber_id), not COUNT(*).
◦  The left join preserves the unused P08 plan.
◦  Its joined subscriber ID is NULL, so COUNT(s.subscriber_id) correctly produces 0.
6. Group by both selected plan fields.
7. Order by p.plan_id.
8. End the query with a semicolon.
*/
-- name: q03_plan_leftjoin
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) as subscribers FROM plans p LEFT JOIN subscribers s ON p.plan_id = s.plan_id GROUP BY p.plan_id, p.plan_name ORDER BY p.plan_id;

/*
2. Start from agents as the left-side table.
3. LEFT JOIN tickets using agent_id.
4. Select exactly:
◦  agent_id
◦  agent_name
5. Keep only agents with no matching ticket:
◦  Test a ticket-table column for IS NULL, such as the ticket primary key.
6. Order by agent_id for deterministic output.
7. End with a semicolon.
*/
-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name FROM agents a LEFT JOIN tickets t ON a.agent_id = t.agent_id WHERE t.ticket_id IS NULL ORDER BY a.agent_id;

/*
1. Create a CTE for billing-ticket subscribers:
◦  Select only subscriber_id.
◦  Filter tickets to category = 'billing'.
◦  Use DISTINCT inside this CTE, so a subscriber with several billing tickets counts once.
2. Create a second CTE the same way for router-ticket subscribers.
3. In the final SELECT, calculate four scalar subqueries, each with COUNT(*) around one set-operation result:
◦  n_union_all: billing IDs UNION ALL router IDs.
◦  n_union: billing IDs UNION router IDs.
◦  n_intersect: billing IDs INTERSECT router IDs.
◦  n_billing_only: billing IDs EXCEPT router IDs.
4. Keep those aliases and that column order exactly.
5. There is no GROUP BY or ORDER BY: the final query returns one aggregate row.
6. End with a semicolon.
*/
-- name: q05_set_operations
SELECT
    (
        SELECT COUNT(*) FROM (
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
            UNION ALL
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
        )
    ) AS n_union_all,
    (
        SELECT COUNT(*) FROM (
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
            UNION
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
        )
    ) AS n_union,
    (
        SELECT COUNT(*) FROM (
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
            INTERSECT
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
        )
    ) AS n_intersect,
    (
        SELECT COUNT(*) FROM (
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
            EXCEPT
            SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
        )
    ) AS n_billing_only;

/*
1. First CTE: select only closed billing tickets:
◦  subscriber_id
◦  resolution_hours
◦  filter category = 'billing'
◦  exclude open tickets with resolution_hours IS NULL
2. Second CTE: aggregate from the first CTE, making these columns:
◦  subscriber_id
◦  COUNT(*) AS n_tickets
◦  average resolution time as avg_hours
◦  group by subscriber_id
3. Final query: select exactly subscriber_id, n_tickets, and avg_hours from the second CTE.
4. Keep only subscriber averages above the overall closed-billing average:
◦  use a single-value subquery that averages resolution_hours from the first CTE.
5. Sort avg_hours descending, then subscriber_id ascending for ties.
6. Return only five rows with LIMIT 5.
*/
-- name: q06_slow_billing_subscribers

WITH closed_billing_tickets AS (
    SELECT subscriber_id, resolution_hours FROM tickets WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
billing_summary AS (SELECT cbt.subscriber_id, COUNT(*) as n_tickets, ROUND(AVG(cbt.resolution_hours), 2) as avg_hours FROM closed_billing_tickets cbt GROUP BY cbt.subscriber_id)

SELECT bs.subscriber_id, bs.n_tickets, bs.avg_hours FROM billing_summary bs WHERE bs.avg_hours > (SELECT ROUND(AVG(resolution_hours), 2) FROM closed_billing_tickets) ORDER BY bs.avg_hours DESC, bs.subscriber_id ASC LIMIT 5;


/*
2. Use an inner query or CTE because you need to calculate window functions before filtering to the top three rows.
3. Select these columns in this order:
◦  city
◦  subscriber_id
◦  monthly_charges_inr
◦  row_num
◦  rnk
◦  dense_rnk
◦  city_avg_charges_inr
4. Define the window functions:
◦  ROW_NUMBER() partitioned by city, ordered by charges descending and then subscriber ID ascending.
◦  RANK() partitioned by city, ordered by charges descending only.
◦  DENSE_RANK() partitioned by city, ordered by charges descending only.
◦  AVG(monthly_charges_inr) partitioned by city; round it to two decimals.
5. In the outer query, filter to row_num <= 3.
6. Order final output by city, then row_num.
*/
-- name: q07_top_per_city
WITH ranked_city AS (
    SELECT city, subscriber_id, monthly_charges_inr, ROW_NUMBER() OVER ( PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num, RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk, DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk, ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr FROM ranked_city WHERE row_num <= 3 ORDER BY city ASC, row_num ASC;

/*
2. Create a CTE over all monthly_usage rows first. Do not filter to October inside the CTE, because LAG and the three-month window need the earlier months available.
3. In the CTE, calculate:
◦  prior month usage with LAG(data_gb) partitioned by subscriber_id, ordered by month;
◦  three-month moving average with AVG(data_gb) using:
     ROWS BETWEEN 2 PRECEDING AND CURRENT ROW.

4. In the outer query, filter the CTE to month = '2026-10'.
5. Select exactly, in order:
◦  subscriber_id
◦  October data_gb as usage_oct_gb
◦  lagged value as usage_sep_gb
◦  percentage change as usage_change_pct
◦  moving average as usage_3m_avg_gb
6. Use 100.0 * (October - September) / September for the percentage, so SQLite uses real-number division.
7. Round only usage_change_pct and usage_3m_avg_gb to two decimals.
8. Order final rows by subscriber_id.
*/
-- name: q08_usage_trend

WITH monthly_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb AS usage_oct_gb,
        LAG(data_gb, 1) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
        ) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_raw
    FROM monthly_usage
)
SELECT
    subscriber_id,
    usage_oct_gb,
    usage_sep_gb,
    ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
    ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
FROM monthly_window
WHERE month = '2026-10'
ORDER BY subscriber_id ASC;

-- name: q09_features
WITH ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets    
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb AS usage_oct_gb,
        LAG(data_gb, 1) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
        ) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_raw
    FROM monthly_usage
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ts.tickets_90d,
    ts.avg_resolution_hours,
    hp.high_priority_tickets,
    ROUND(100.0 * (uw.usage_oct_gb - uw.usage_sep_gb) / uw.usage_sep_gb, 2) AS usage_change_pct,
    ROUND(uw.usage_3m_avg_raw, 2) AS usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers AS s
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
INNER JOIN usage_window AS uw
    ON s.subscriber_id = uw.subscriber_id
   AND uw.month = '2026-10'
LEFT JOIN ticket_summary AS ts
    ON s.subscriber_id = ts.subscriber_id
LEFT JOIN high_priority_summary AS hp
    ON s.subscriber_id = hp.subscriber_id
ORDER BY s.subscriber_id ASC;