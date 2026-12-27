use strategy_transfer::*;

fn sum(s: &Strategy) -> f64 {
    s.iter().map(|&x| f64::from(x)).sum()
}
fn flat(_: &Strategy) -> f64 {
    0.0
}
fn nan(_: &Strategy) -> f64 {
    f64::NAN
}

#[test]
fn a_source_that_teaches_nothing_is_rarely_significant() {
    let source = Domain::new("flat", 8, flat);
    let target = Domain::new("sum", 8, sum);
    let hits = (1..=200u64)
        .filter(|&s| StatisticalTest::run(&source, &target, 200, 199, s * 7919).significant)
        .count();
    assert!(hits <= 25, "{hits} of 200 runs reported significance");
}

#[test]
fn p_value_matches_enumeration() {
    let source = Domain::new("flat", 4, flat);
    let target = Domain::new("sum", 4, sum);
    let all: Vec<f64> = (0..81)
        .map(|n| (0..4).map(|i| f64::from(n / 3i32.pow(i) % 3 - 1)).sum())
        .collect();
    for seed in 1..=20u64 {
        let observed = TransferExperiment::new(source.clone(), target.clone(), 50)
            .with_seed(seed)
            .run()
            .transferred_fitness;
        let ge = all.iter().filter(|&&v| v >= observed).count() as f64 / 81.0;
        let le = all.iter().filter(|&&v| v <= observed).count() as f64 / 81.0;
        let exact = (2.0 * ge.min(le)).min(1.0);
        let got = StatisticalTest::run(&source, &target, 50, 20_000, seed).p_value;
        assert!(
            (got - exact).abs() < 0.04,
            "seed {seed}: {got} against {exact}"
        );
    }
}

#[test]
fn zero_budget_is_not_known() {
    let d = Domain::new("sum", 4, sum);
    let (strategy, fitness) = d.train(0, &mut 1);
    assert!(strategy.is_empty() && fitness.is_nan());
    let test = StatisticalTest::run(&d, &d, 0, 10, 1);
    assert!(test.p_value.is_nan() && !test.significant);
    assert_eq!(BaselineComparison::run(&d, &d, 0, 1).transferred_rank, 0);
}

#[test]
fn nan_fitness_is_not_known() {
    let d = Domain::new("nan", 4, nan);
    assert!(d.train(10, &mut 1).1.is_nan());
    assert_eq!(BaselineComparison::run(&d, &d, 10, 1).transferred_rank, 0);
    let (metrics, _) = TransferMetrics::analyze_domains(&[d.clone(), d], 10, 1);
    assert_eq!(metrics.total_experiments, 0);
}

#[test]
fn largest_seed_does_not_overflow() {
    let d = Domain::new("sum", 4, sum);
    TransferMetrics::analyze_domains(&[d.clone(), d], 5, u64::MAX);
}

#[test]
fn relative_gain_over_a_zero_baseline_is_not_zero() {
    let d = Domain::new("sum", 4, sum);
    let mut r = TransferExperiment::new(d.clone(), d, 5).run();
    r.scratch_fitness = 0.0;
    r.transferred_fitness = 3.0;
    assert!(r.relative_transfer_gain().is_nan());
}
