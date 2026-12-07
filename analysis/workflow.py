def evaluate(path, output, *, load, train, report):
    x, y = load(path)
    output.mkdir(parents=True, exist_ok=True)
    x.describe(include="all").to_csv(output / "summary.csv")
    observed, predicted = train(x, y)
    report(observed, predicted, output)
