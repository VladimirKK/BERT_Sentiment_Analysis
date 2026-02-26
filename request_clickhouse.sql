select Id as review_id, toDateTime(Time) as dt, Score as rating, 
    multiIf(Score=1, 'negative', Score=5, 'positive', 'neutral') as sentiment,
    Text AS review 
from simulator.flyingfood_reviews
order by Id