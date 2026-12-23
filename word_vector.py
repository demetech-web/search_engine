from gensim.models import Word2Vec

sentences = [
    "we build custom software and web portals",
    "we build bespoke apps and web portals",
    "our team deploys asterisk telecom servers",
    "cloud calling runs on asterisk telecom servers",
    "smart agents automate replies inside company workflows",
    "ai bots answer tickets inside company workflows",
]

tokenized = [line.lower().split() for line in sentences]

model = Word2Vec(
    sentences=tokenized,
    vector_size=5,
    window=2,
    min_count=1,
    sg=1,
    epochs=100,
    seed=42,
)

print("Vector for 'web':", model.wv["web"].round(3))
print("Most similar to 'web':", model.wv.most_similar("web", topn=3))
print("Similarity('software', 'apps'):", round(float(model.wv.similarity("software", "apps")), 3))
