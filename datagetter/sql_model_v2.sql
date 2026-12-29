CREATE VIEW summary.v_client_returns_model_dataset_V2 AS
SELECT os.household_id,
       os.order_id,
       targets.next_order_in_18m,
       targets.next_order_until_nxt_yr,
       targets.next_purchase_in_18m,
       targets.next_purchase_until_nxt_yr,
       targets.startAt_avg_date,
       targets.startAt_avg_plus_2std_date,
       os.status_id,
       os.reportAt_estimated,
       os.dayToStart,
       DATEDIFF(DAY, hs.min_cli_created_at, os.reportAt)                as createdAt_diff,
       os.first_order,
       os.endsAt,
       YEAR(os.endsAt)                                                  as endsAt_yr,
       MONTH(os.endsAt)                                                 as endsAt_mth,
       DAY(os.endsAt)                                                   as endsAt_day,
       DAY(dt_e.Week_Of_Year)                                           as endsAt_woy,
       DATEPART(WEEKDAY, os.endsAt)                                     AS endsAt_wday,
       IIF(os.withdrawnAt = '9999-12-31', NULL, os.withdrawnAt)         as withdrawnAt,
       CONVERT(INT, os.price)                                           as price,
       CONVERT(INT, os.TTV_tr)                                          as TTV_tr,
       IIF(os.TTV_tr IS NULL, os.BookingPrice, CONVERT(INT, os.TTV_tr)) as TTV_tr_and_booking,
       os.BookingPrice,
       CONVERT(INT, os.TTV_sum)                                         as TTV_sum,
       CONVERT(INT, os.provision_tr)                                    as provision_tr,
       MIN(co.country_id) OVER (PARTITION BY v2.country_name)           as country_name,
       p.new_contractor_name                                            as TO_name,
       os.transport_id                                                  as transport,
       os.salesGroup_id,
       os.Country_exotic,
       os.Destination_id,
       os.dept_id,
       os.departPort_id,
       os.airlines_id,
       os.device_id,
       os.hotel_id,
       h.kategoria_hotelu                                               as hotel_category,
       h.opinie                                                         as hotel_reviews,
       h.ocena                                                          as hotel_rating,
       os.lastMinute,
       os.client_age,
       os.cli_ageBucket_id,
       os.pax,
       os.pax_adult,
       os.pax_child,
       os.pax_infant,
       os.SquadShort_id,
       os.catering_id,
       os.season_id,
       os.tripDuration,
       os.tripType_id,
       os.tick_source_id,
       os.tick_source_medium_id,
       os.offer_dedicated,
       os.reklamacja,
       os.reklamacja_decyzja,
       os.udost_nagrania,
       os.on_request,
       os.employee_email,
       os.overused_contact,
       os.button_type_id,
       os.ubezpieczenie,
       os.ubezpieczenie_dni,
       os.salecontract_not_equal,
       os.covid_status_id,
       os.migracja,
       business.clients_buying_7d,
       business.pct_anulowanych,
       business.NPS_REL_value,
       hs.WOJ,
       hs.city_Urban_vs_Rural_id,
       hs.TERC,
       hs.city_ludNaKm2,
       hs.city_lud,
       hs.city_pow_wHa,
       hs.gminaType_id,
       hs.citySize_id,
       hs.SYM,
       hs.cityName,
       hs.Long,
       hs.Lat,
       hs.gender_id,
       hs.postalCode,
       CONVERT(INT, ncr.cum_provision)                                  AS cum_provision,
       CASE
           WHEN IIF(365 - DATEDIFF(DAY, os.reportAt, endsAt) >= 0, 365 - DATEDIFF(DAY, os.reportAt, endsAt), 0)
               <= 0 THEN 0
           ELSE IIF(365 - DATEDIFF(DAY, os.reportAt, endsAt) >= 0, 365 - DATEDIFF(DAY, os.reportAt, endsAt), 0)
           END                                                          as blocked_period,
       365 - DATEDIFF(DAY, os.reportAt, endsAt) -
       DATEDIFF(DAY, endsAt, GETDATE())                                    blocked_period_today,
       os.reportAt,
       dateagg.reportAt_diff,
       dateagg.row,
       dateagg.reportAt_diff_today,
       dateagg.nth_purchase,
       dateagg.nth,
       dateagg.nth_purch_potential,
       dateagg.reportAt_yr,
       dateagg.reportAt_mth,
       dateagg.reportAt_woy,
       dateagg.reportAt_day,
       dateagg.reportAt_wday,
       dateagg.reportAt_avg_woy,
       dateagg.reportAt_std_woy,
       dateagg.reportAt_purch_avg_woy,
       dateagg.reportAt_purch_std_woy,
       os.startAt,
       dateagg.startAt_yr,
       dateagg.startAt_mth,
       dateagg.startAt_woy,
       dateagg.startAt_day,
       dateagg.startAt_wday,
       dateagg.startAt_avg_woy,
       dateagg.startAt_std_woy,
       dateagg.startAt_purch_avg_woy,
       dateagg.startAt_purch_std_woy,
       dateagg.TTV_tr_avg_woy,
       dateagg.TTV_tr_std_woy,
       dateagg.hotel_category_avg_woy,
       dateagg.hotel_category_std_woy,
       dateagg.hotel_reviews_avg_woy,
       dateagg.hotel_reviews_std_woy,
       dateagg.hotel_rating_avg_woy,
       dateagg.hotel_rating_std_woy,
       next18m.webform_until_14M_after_order,
       next18m.mail_until_14M_after_order,
       next18m.koszyk_until_14M_after_order,
       next18m.call_until_14M_after_order,
       next18m.webform_days_until_next,
       next18m.mail_days_until_next,
       next18m.koszyk_days_until_next,
       next18m.call_days_until_next,
       next18m.webform_after_endsAt,
       next18m.mail_after_endsAt,
       next18m.koszyk_after_endsAt,
       next18m.call_after_endsAt,
       next18m.vouchers_until_14M_after_order,
       next18m.vouchers_days_until_next,
       next18m.vouchers_after_endsAt,
       next18m.vouchers_wartosc_zl,
       next18m.voucher_life_avg,
       next18m.voucher_life_left,
       next18m.vouchers_bk_until_14M_after_order,
       next18m.vouchers_bk_days_until_next,
       next18m.vouchers_bk_after_endsAt,
       next18m.vouchers_amount_zl,
       next18m.vouchers_balance_zl,
       ev3m.webform_3M,
       ev3m.mail_3M,
       ev3m.koszyk_3M,
       ev3m.payment_3M,
       ev3m.call_3M,
       ev3m.vouch_actv_3M,
       ev1y.webform_1Y,
       ev1y.mail_1Y,
       ev1y.koszyk_1Y,
       ev1y.payment_1Y,
       ev1y.call_1Y,
       ev3y.webform_3Y,
       ev3y.mail_3Y,
       ev3y.koszyk_3Y,
       ev3y.payment_3Y,
       ev3y.call_3Y,
       evYall.webform_all,
       evYall.mail_all,
       evYall.koszyk_all,
       evYall.payment_all,
       evYall.call_all,
       ev1ycmp.data_wplyniecia_3M,
       ev1ycmp.data_decyzji_3M,
       nps3y.NPS_REL_3Y_avg,
       nps3y.NPS_TRAN_3Y_avg,
       nps3y.PAX_3Y_avg,
       last1.NPS_REL_last,
       last1.NPS_TRAN_last,
       last1.phone_last,
       last1.email_last,
       lastpur.reportAt_diff_purch,
       lastpur.reportAt_diff_purch_1st,
       lastpur.reportAt_diff_last_end,
       NULL                                                             as row_multi,
       NULL                                                             as row_multi_cnt,
       NULL                                                             as row_multi_purch,
       NULL                                                             as leader_order_id,
       NULL                                                             as TTV_sum_multi,
       NULL                                                             as TTV_tr_multi,
       cs.test_client,
       NULL                                                             as participant_occurrences,
       COALESCE(u.description, 'b.d.')                                  as user_description,
       COALESCE(sales_group_id, 0)                                      as user_team_id,
       COALESCE(DATEDIFF(DAY, os.reportAt, u.created_at), 0)            as user_experience,
       COALESCE(user_leads.user_leads_last_mth, 0)                      as user_leads_last_mth,
       COALESCE(user_leads.user_sales, 0)                               as user_sales_last_mth,
       COALESCE(user_leads.c2, 0)                                       as user_C2_last_mth,
       NULL                                                             as GUS_woj_q_inflacja,
       NULL                                                             as GUS_pow_m_bezrobocie


FROM analizy.summary.order_summary os WITH (nolock)
         LEFT JOIN MYSQL.wakacje2.hotele h WITH (nolock) ON h.id_hotele = os.Hotel_id
         INNER JOIN OLAP.dim.Country co WITH (nolock) ON os.Country_id = co.country_id
         INNER JOIN OLAP.dim.provider p WITH (nolock) ON p.provider_id = os.provider_id
         INNER JOIN analizy.summary.client_summary cs WITH (nolock) ON cs.client_id = os.client_id
         LEFT JOIN OLAP.dim.v_DATE_FULL dt_e WITH (nolock) ON dt_e.Date = os.endsAt
         INNER JOIN analizy.summary.household_summary_most_complete_data hs WITH (nolock)
                    ON hs.household_id = os.household_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_V2_business business WITH (nolock)
                   ON business.Date = os.reportAt
         LEFT JOIN analizy.summary.client_returns_model_dataset_next_18M_events next18m WITH (nolock)
                   ON next18m.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_3M_events ev3m WITH (nolock)
                   ON ev3m.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_1Y_events ev1y WITH (nolock)
                   ON ev1y.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_3Y_events ev3y WITH (nolock)
                   ON ev3y.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_Yall_events evYall WITH (nolock)
                   ON evYall.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_1Ycmp_events ev1ycmp WITH (nolock)
                   ON ev1ycmp.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_3Ynps_events nps3y WITH (nolock)
                   ON nps3y.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_1last_events last1 WITH (nolock)
                   ON last1.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_DATE_aggregation dateagg WITH (nolock)
                   ON dateagg.order_id = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_last_purchase lastpur WITH (nolock)
                   ON lastpur.order_id = os.order_id
         LEFT JOIN OLAP.fact.New_Customer_Retention ncr WITH (nolock)
                   ON ncr.ret_order = os.order_id
         LEFT JOIN analizy.summary.client_returns_model_dataset_targets targets WITH (nolock)
                   ON targets.order_id = os.order_id
         LEFT JOIN ino.fact.[user] u WITH (nolock)
                   ON u.id = os.user_id AND u.last_name IS NOT NULL AND u.id NOT IN (0, 1, 2)
         LEFT JOIN analizy.time.user_mth_last_leads_sales user_leads ON user_leads.order_id = os.order_id
go
