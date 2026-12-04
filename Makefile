.PHONY: report analytics visuals app test

report:
	python3 src/analyse_box_office.py --top 10

analytics:
	python3 -m src.advanced_analytics

visuals:
	python3 -m src.generate_visuals

app:
	streamlit run app/streamlit_app.py

test:
	python3 -m unittest discover -s tests -v
