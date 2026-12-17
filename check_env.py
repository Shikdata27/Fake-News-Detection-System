import sys
import traceback

checks = [
    ('python', lambda: sys.version),
    ('streamlit', lambda: __import__('streamlit').__version__),
    ('sklearn', lambda: __import__('sklearn').__version__),
    ('numpy', lambda: __import__('numpy').__version__),
    ('requests', lambda: __import__('requests').__version__),
    ('bs4', lambda: __import__('bs4').__version__),
    ('plotly', lambda: __import__('plotly').__version__),
    ('pypdf', lambda: __import__('pypdf').__version__),
]

print('Environment checks:')
for name, fn in checks:
    try:
        v = fn()
        print(f"- {name}: OK ({v})")
    except Exception as e:
        print(f"- {name}: ERROR -> {e}")

print('\nAttempting to load model pickles:')
import pickle
import os
for fname in ['advanced_fake_news_model.pkl', 'advanced_fake_news_vectorizer.pkl', 'fake_news_model.pkl', 'fake_news_vectorizer.pkl']:
    path = os.path.join(os.getcwd(), fname)
    if not os.path.exists(path):
        print(f"- {fname}: NOT FOUND")
        continue
    try:
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        print(f"- {fname}: LOADED OK -> type {type(obj)}")
    except Exception as e:
        print(f"- {fname}: LOAD ERROR -> {e}")
        traceback.print_exc()

print('\nDone')
