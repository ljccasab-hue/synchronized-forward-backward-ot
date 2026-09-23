#!/bin/bash

for repeat in {1..3}; do
    python icnn_reverse.py --subset 3000
    python icnn.py --subset 3000
done

for repeat in {1..3}; do
    python neural_ot_reverse.py --subset 3000
    python neural_ot.py --subset 3000
done

for repeat in {1..3}; do
    python straight_ot.py --subset 3000
done

python chexnet_predictions_generic.py --model_type straight
python chexnet_predictions_generic.py --model_type neural
python chexnet_predictions_generic.py --model_type icnn