# Fieldwork Report — New Chacha Dhaba

## Location
- **Dhaba Name:** New Chacha Dhaba
- **Address:** 26/2, Near Geeta Bhawan, Shahdara, Delhi – 110032
- **Type:** Local Pure-Veg Indian Dhaba

## Date and Time
- **Visit Date:** 30 December 2026
- **Arrival Time:** 1:34 PM
- **Departure Time:** 2:00 PM
- **Observation Duration:** 26 minutes
- **Observation Period:** Afternoon

## Person Interviewed
- **Name:** Krishna
- **Role:** Owner
- **Business:** New Chacha Dhaba

## Conversation Notes

During my visit, I spoke with Krishna, the owner, about the dhaba's daily operations and customer-flow problems.

The following points summarize the information shared during the conversation:

1. Customers sometimes visit the dhaba but leave without placing an order.
2. Customer waiting time and customer management can be challenging, especially when customers are waiting for their orders.
3. Orders are recorded in a register, but customer waiting times and people leaving without ordering are not systematically tracked.

## Daily Business Challenges

- Managing customers during busy periods can be difficult.
- Some customers may leave without ordering.
- Waiting time can affect the customer experience.
- Keeping track of customer entries, completed orders, and missed orders together is difficult.
- Afternoon hours may have higher customer activity.

## Existing Method of Managing the Problem

- Orders are written in a register.
- Customer waiting times are not regularly recorded.
- Customers who leave without ordering are not systematically counted.
- There is no combined record of customer footfall, orders, waiting times, and missed sales opportunities.

## Problem Frequency and Business Impact

- **Frequency:** Customers sometimes leave without placing an order.
- **Waiting Time:** Waiting can be a problem for customers, particularly when orders take longer.
- **Time Impact:** Customers may have to wait longer, but the exact average waiting time was not recorded.
- **Financial Impact:** Customers leaving without ordering may result in missed sales opportunities. The exact financial loss is not available.
- **Customer Impact:** Long waiting times and difficulty in customer management may affect customer satisfaction and encourage customers to leave.

## Existing Method Limitations

The current register-based method helps maintain order records, but it does not provide a complete picture of customer flow.

- It does not systematically count people passing the dhaba.
- It does not record how many customers enter but leave without ordering.
- It does not track customer waiting times.
- It does not automatically compare busy and slow time slots.
- It does not connect customer footfall with completed orders.

## Surprising Observation

One noticeable observation during the visit was that the dhaba had an active front counter and visible customer activity, while the surrounding setup appeared somewhat untidy. This made cleanliness and the overall customer experience relevant factors to consider when studying why customers choose to enter or leave a local dhaba.

## Proposed Software Tool

I propose a lightweight, offline customer-footfall and order-conversion tracking tool for small local Indian dhabas like New Chacha Dhaba.

The tool is intended to help the owner:

1. Track the number of people passing the dhaba.
2. Record how many people enter and how many place orders.
3. Identify customers who leave without ordering.
4. Record customer waiting times.
5. Compare busy and slow time slots.
6. Record prices and relevant weather conditions.
7. View daily customer-flow and order summaries.
8. Understand possible reasons for missed orders.
9. Make practical improvements in customer management and food preparation.

## Useful Features for the Owner

The following features are relevant to the business problem:

- Simple customer footfall tracking.
- Order and walk-away tracking.
- Waiting-time monitoring.
- Time-slot comparison.
- Price and sales-related information.
- Weather and observation notes.
- Simple dashboard with customer-flow summaries.
- Offline accessibility for a small local business.

These are proposed features based on the observed business problem, not confirmed feature requests from the owner.

## How I Collected `data.csv`

I collected the available business data by referring to the order register maintained at New Chacha Dhaba. During my field visit, I spoke with Krishna, the owner, and understood how orders were recorded in the register.

I used the available register entries to organize the relevant information into a structured CSV dataset. The register provided information about recorded orders, while additional fields such as customer footfall, waiting time, weather, and observation notes were included for customer-flow analysis where applicable.

The project data structure includes the following fields:

- `date` – Observation date.
- `slot` – Time slot.
- `day_type` – Type of day.
- `price_inr` – Price in Indian rupees.
- `wait_mins` – Waiting time in minutes.
- `footfall_passed` – Number of people passing the dhaba.
- `dosas_sold` – Number of dosas sold.
- `weather` – Weather conditions.
- `notes` – Additional observations.

## Photos / Fieldwork Evidence

### Photo 1 — Dhaba Front View
- **File:** Dhaba front view  2026-12-30 at 1.34 PM.jpeg
- **Description:** Front view of New Chacha Dhaba showing the counter, entrance, and surrounding shop area.
- **Timestamp:** 30 December 2026, 1:34 PM IST

### Photo 2 — Dhaba Inside view
- **File:** Inside view  2026-12-30 at 1.34 PM.jpeg
- **Description:** New Chacha Dhaba's menu board displaying food items and their prices.
- **Timestamp:** 30 December 2026, 1:34 PM IST

## Project Link

**Live Streamlit Application:**

https://hnrtuewmktt8byuyqbcxx7.streamlit.app/

## Conclusion

The field visit to New Chacha Dhaba helped me understand the customer-flow and order-conversion challenges faced by a small local pure-veg Indian dhaba.

The existing register-based method records orders but does not systematically track passersby, walk-away customers, or waiting times.

A lightweight offline tool focused on customer footfall, waiting times, and order conversion can help the owner understand customer-flow patterns and identify possible opportunities to improve daily operations.