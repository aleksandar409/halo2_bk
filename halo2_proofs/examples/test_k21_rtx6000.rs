// Performance test for k=21 on RTX PRO 6000 WS (Blackwell GB202)

extern crate criterion;

use ff::PrimeField;
use halo2_proofs::circuit::{Layouter, SimpleFloorPlanner, Value};
use halo2_proofs::plonk::*;
use halo2_proofs::poly::commitment::Params;
use halo2_proofs::poly::kzg::multiopen::VerifierGWC;
use halo2_proofs::poly::{commitment::ParamsProver, Rotation};
use halo2_proofs::transcript::{Blake2bRead, Blake2bWrite, Challenge255};
use halo2curves::bn256::{Bn256, Fr, G1Affine};
use rand_core::OsRng;
use std::env;
use std::time::Instant;

use halo2_proofs::{
    poly::kzg::{
        commitment::{KZGCommitmentScheme, ParamsKZG},
        multiopen::ProverGWC,
        strategy::SingleStrategy,
    },
    transcript::{TranscriptReadBuffer, TranscriptWriterBuffer},
    icicle::try_load_and_set_backend_device,
};

use std::marker::PhantomData;

#[derive(Clone, Default)]
struct TestCircuit<F: PrimeField> {
    _marker: PhantomData<F>,
    k: u32,
}

#[derive(Clone)]
struct TestConfig {
    advice: [Column<Advice>; 3],
    instance: Column<Instance>,
    selector: Selector,
}

impl<F: PrimeField> Circuit<F> for TestCircuit<F> {
    type Config = TestConfig;
    type FloorPlanner = SimpleFloorPlanner;
    #[cfg(feature = "circuit-params")]
    type Params = ();

    fn without_witnesses(&self) -> Self {
        Self {
            _marker: PhantomData,
            k: self.k,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> TestConfig {
        let advice = [
            meta.advice_column(),
            meta.advice_column(),
            meta.advice_column(),
        ];
        let instance = meta.instance_column();
        let selector = meta.selector();

        for column in &advice {
            meta.enable_equality(*column);
        }
        meta.enable_equality(instance);

        meta.create_gate("test_gate", |meta| {
            let s = meta.query_selector(selector);
            let a = meta.query_advice(advice[0], Rotation::cur());
            let b = meta.query_advice(advice[1], Rotation::cur());
            let c = meta.query_advice(advice[2], Rotation::cur());

            vec![s * (a + b - c)]
        });

        TestConfig {
            advice,
            instance,
            selector,
        }
    }

    fn synthesize(
        &self,
        config: TestConfig,
        mut layouter: impl Layouter<F>,
    ) -> Result<(), Error> {
        let n = (1 << self.k) - 100;
        
        layouter.assign_region(
            || "test region",
            |mut region| {
                for i in 0..n {
                    config.selector.enable(&mut region, i)?;
                    
                    let a = F::from(i as u64);
                    let b = F::from((i + 1) as u64);
                    let c = a + b;
                    
                    region.assign_advice(|| "a", config.advice[0], i, || Value::known(a))?;
                    region.assign_advice(|| "b", config.advice[1], i, || Value::known(b))?;
                    region.assign_advice(|| "c", config.advice[2], i, || Value::known(c))?;
                }
                Ok(())
            },
        )
    }
}

fn main() {
    println!("================================================================");
    println!("RTX PRO 6000 WS - k=21 Performance Test");
    println!("================================================================");
    println!("GPU: Blackwell GB202 (SM 12.0)");
    println!("VRAM: 96GB GDDR7");
    println!("CUDA Cores: 24,064");
    println!("================================================================\n");

    // Setup environment
    env::set_var("ICICLE_SMALL_K_FFT", "0");
    env::set_var("RUST_LOG", "halo2_proofs=info");
    
    // Initialize GPU
    println!("Initializing CUDA backend...");
    match try_load_and_set_backend_device("CUDA") {
        Ok(_) => println!("✓ CUDA backend initialized\n"),
        Err(e) => {
            eprintln!("✗ Failed to initialize CUDA: {:?}", e);
            eprintln!("Make sure ICICLE_BACKEND_INSTALL_DIR_CIRCOM is set");
            return;
        }
    }

    // Check GPU memory
    use icicle_runtime::get_available_memory;
    if let Ok((total, free)) = get_available_memory() {
        println!("GPU Memory:");
        println!("  Total: {} GB", total / 1024 / 1024 / 1024);
        println!("  Free:  {} GB", free / 1024 / 1024 / 1024);
        println!("  Used:  {} GB\n", (total - free) / 1024 / 1024 / 1024);
    }

    let k = 21;
    println!("Circuit Configuration:");
    println!("  k = {}", k);
    println!("  Constraints: 2^{} = {}", k, 1 << k);
    println!("  Expected size: Large (perfect for GPU)\n");

    // Generate parameters
    println!("Generating parameters...");
    let start = Instant::now();
    let params = ParamsKZG::<Bn256>::setup(k, OsRng);
    println!("✓ Parameters generated in {:?}\n", start.elapsed());

    // Create circuit
    let circuit = TestCircuit {
        _marker: PhantomData,
        k,
    };

    // Generate verification key
    println!("Generating verification key...");
    let start = Instant::now();
    let vk = keygen_vk(&params, &circuit).expect("vk generation failed");
    println!("✓ VK generated in {:?}\n", start.elapsed());

    // Generate proving key
    println!("Generating proving key...");
    let start = Instant::now();
    let pk = keygen_pk(&params, vk, &circuit).expect("pk generation failed");
    println!("✓ PK generated in {:?}\n", start.elapsed());

    // Prepare instance
    let instances = vec![Fr::from(42)];

    // Warm-up runs
    println!("================================================================");
    println!("WARM-UP (GPU initialization)");
    println!("================================================================\n");
    
    for i in 1..=3 {
        let start = Instant::now();
        let mut transcript = Blake2bWrite::<Vec<u8>, G1Affine, Challenge255<_>>::init(vec![]);
        create_proof::<KZGCommitmentScheme<Bn256>, ProverGWC<_>, _, _, _, _>(
            &params,
            &pk,
            &[circuit.clone()],
            &[&[&instances]],
            OsRng,
            &mut transcript,
        ).expect("proof generation failed");
        println!("  Warm-up iteration {}: {:?}", i, start.elapsed());
    }
    
    println!();

    // Benchmark runs
    println!("================================================================");
    println!("BENCHMARK (10 iterations)");
    println!("================================================================\n");
    
    let mut times = Vec::new();
    for i in 1..=10 {
        let start = Instant::now();
        let mut transcript = Blake2bWrite::<Vec<u8>, G1Affine, Challenge255<_>>::init(vec![]);
        create_proof::<KZGCommitmentScheme<Bn256>, ProverGWC<_>, _, _, _, _>(
            &params,
            &pk,
            &[circuit.clone()],
            &[&[&instances]],
            OsRng,
            &mut transcript,
        ).expect("proof generation failed");
        
        let elapsed = start.elapsed();
        times.push(elapsed.as_millis());
        println!("  Iteration {:2}: {:4}ms", i, elapsed.as_millis());
    }

    // Statistics
    println!();
    println!("================================================================");
    println!("RESULTS");
    println!("================================================================\n");
    
    let avg = times.iter().sum::<u128>() / times.len() as u128;
    let min = *times.iter().min().unwrap();
    let max = *times.iter().max().unwrap();
    let stddev = {
        let variance = times.iter()
            .map(|t| {
                let diff = (*t as f64) - (avg as f64);
                diff * diff
            })
            .sum::<f64>() / times.len() as f64;
        variance.sqrt()
    };
    
    println!("Statistics:");
    println!("  Average:  {}ms", avg);
    println!("  Minimum:  {}ms", min);
    println!("  Maximum:  {}ms", max);
    println!("  Std Dev:  {:.2}ms", stddev);
    println!();
    
    let throughput = 1000.0 / (avg as f64);
    println!("Throughput: {:.2} proofs/second", throughput);
    println!();
    
    // Performance analysis
    println!("================================================================");
    println!("PERFORMANCE ANALYSIS");
    println!("================================================================\n");
    
    println!("Expected Performance Targets:");
    println!("  Excellent:  < 350ms");
    println!("  Good:       350-450ms");
    println!("  Moderate:   450-600ms");
    println!("  Needs work: > 600ms");
    println!();
    
    if avg < 350 {
        println!("✓✓✓ EXCELLENT! {}ms - Optimizations working perfectly!", avg);
    } else if avg < 450 {
        println!("✓✓ GOOD! {}ms - Strong performance for k=21", avg);
    } else if avg < 600 {
        println!("✓ MODERATE: {}ms - Consider further optimization", avg);
    } else {
        println!("⚠ SLOW: {}ms - Check GPU utilization and config", avg);
    }
    
    println!();
    println!("Comparison:");
    println!("  RTX 3080 (stock):       ~1500-2000ms (often OOM)");
    println!("  RTX 6000 (before opt):  ~600-700ms");
    println!("  RTX 6000 (target):      ~300-400ms");
    println!("  Your result:            ~{}ms", avg);
    println!();
    
    let speedup_vs_stock = 650.0 / (avg as f64);
    let speedup_vs_3080 = 1750.0 / (avg as f64);
    
    println!("Performance vs Baseline:");
    println!("  vs RTX 6000 (stock): {:.2}x faster", speedup_vs_stock);
    println!("  vs RTX 3080:         {:.2}x faster", speedup_vs_3080);
    println!();
    
    // Memory check
    if let Ok((total, free)) = get_available_memory() {
        println!("Final GPU Memory:");
        println!("  Free: {} GB / {} GB", free / 1024 / 1024 / 1024, total / 1024 / 1024 / 1024);
        
        let used_pct = ((total - free) as f64 / total as f64) * 100.0;
        if used_pct < 50.0 {
            println!("  ✓ Plenty of headroom for larger circuits!");
        }
    }
    
    println!();
    println!("================================================================");
    println!("Test Complete!");
    println!("================================================================");
}

