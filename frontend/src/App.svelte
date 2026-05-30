<script>
  import { onMount } from 'svelte';
  import {
    Brain,
    CheckCircle2,
    ImageUp,
    LoaderCircle,
    ScanSearch
  } from '@lucide/svelte';

  const apiUrl = 'http://127.0.0.1:8000/analyze';
  const evaluationUrl = 'http://127.0.0.1:8000/evaluation';

  let selectedFile = null;
  let result = null;
  let evaluation = null;
  let evaluationError = '';
  let error = '';
  let loading = false;

  function percent(value) {
    return typeof value === 'number' ? `${Math.round(value * 100)}%` : '--';
  }

  async function loadEvaluation() {
    try {
      const response = await fetch(evaluationUrl);
      if (!response.ok) {
        evaluationError = '평가 지표 없음';
        return;
      }
      evaluation = await response.json();
      evaluationError = '';
    } catch {
      evaluationError = '평가 지표 없음';
    }
  }

  onMount(loadEvaluation);

  function handleFile(event) {
    selectedFile = event.target.files?.[0] ?? null;
    result = null;
    error = '';
  }

  async function analyze() {
    if (!selectedFile) {
      error = '분석할 MRI 이미지를 먼저 선택하세요.';
      return;
    }

    loading = true;
    error = '';

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch(apiUrl, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail ?? '이미지 분석에 실패했습니다.');
      }

      result = await response.json();
    } catch (analysisError) {
      error = analysisError.message;
    } finally {
      loading = false;
    }
  }

  $: maxHistogramCount = result
    ? Math.max(...result.features.histogram.map((bucket) => bucket.count), 1)
    : 1;
</script>

<main class="shell">
  <section class="workspace">
    <section class="analysis">
      <header class="topbar">
        <div>
          <p>MRI Analysis</p>
          <h1>Medical Imaging Dashboard</h1>
        </div>
        <div class="status">
          <CheckCircle2 size={18} />
          FastAPI ready
        </div>
      </header>

      <section class="upload-panel">
        <label class="dropzone">
          <ImageUp size={28} />
          <span>{selectedFile ? selectedFile.name : 'MRI 이미지 업로드'}</span>
          <input accept="image/*" type="file" on:change={handleFile} />
        </label>
        <button disabled={loading} on:click={analyze}>
          {#if loading}
            <LoaderCircle class="spin" size={18} />
            분석 중
          {:else}
            <ScanSearch size={18} />
            분석 실행
          {/if}
        </button>
      </section>

      {#if error}
        <p class="error">{error}</p>
      {/if}

      <section class="grid">
        <div class="image-panel">
          <div class="panel-header">
            <h2>{result?.annotated_image ? 'Detected MRI' : 'Processed MRI'}</h2>
            <span>{result?.filename ?? 'No image'}</span>
          </div>
          {#if result}
            <img src={result.annotated_image ?? result.preview_image} alt="MRI analysis preview" />
          {:else}
            <div class="empty-preview">
              <Brain size={42} />
            </div>
          {/if}
        </div>

        <div class="metrics-panel">
          <div class="panel-header">
            <h2>Feature Analysis</h2>
            <span>Histogram / PSNR / SSIM</span>
          </div>

          <div class="metric-row">
            <div>
              <span>PSNR</span>
              <strong>{result?.features.psnr ?? '--'}</strong>
            </div>
            <div>
              <span>SSIM</span>
              <strong>{result?.features.ssim ?? '--'}</strong>
            </div>
            <div>
              <span>Mean</span>
              <strong>{result?.features.mean_intensity ?? '--'}</strong>
            </div>
            <div>
              <span>Std</span>
              <strong>{result?.features.std_intensity ?? '--'}</strong>
            </div>
          </div>

          <div class="histogram" aria-label="Histogram">
            {#if result}
              {#each result.features.histogram as bucket}
                <div
                  title={`${bucket.intensity}: ${bucket.count}`}
                  style={`height: ${Math.max((bucket.count / maxHistogramCount) * 100, 2)}%`}
                ></div>
              {/each}
            {:else}
              {#each Array(32) as _, index}
                <div style={`height: ${20 + ((index * 17) % 60)}%`}></div>
              {/each}
            {/if}
          </div>
        </div>
      </section>

      <section class="bottom-grid">
        <div class="prediction-panel">
          <div class="panel-header">
            <h2>AI Model</h2>
            <span>{result?.prediction.model ?? 'Waiting'}</span>
          </div>
          <div class="prediction">
            <strong>{result?.prediction.label ?? '분석 대기'}</strong>
            <span>{result ? `${Math.round(result.prediction.confidence * 100)}% confidence` : '모델 어댑터 준비됨'}</span>
          </div>
          {#if result}
            {#each Object.entries(result.prediction.probabilities) as [label, value]}
              <div class="probability">
                <span>{label}</span>
                <div>
                  <i style={`width: ${value * 100}%`}></i>
                </div>
                <b>{Math.round(value * 100)}%</b>
              </div>
            {/each}
            {#if result.prediction.detections?.length}
              <div class="detections">
                {#each result.prediction.detections as detection, index}
                  <div>
                    <span>#{index + 1}</span>
                    <strong>{detection.label}</strong>
                    <b>{Math.round(detection.confidence * 100)}%</b>
                  </div>
                {/each}
              </div>
            {:else}
              <p class="empty-detections">탐지된 병변 영역이 없습니다.</p>
            {/if}
          {/if}
        </div>

        <div class="evaluation-panel">
          <div class="panel-header">
            <h2>Evaluation</h2>
            <span>{evaluation ? 'Validation dataset' : evaluationError || 'Loading'}</span>
          </div>
          <div class="score-grid">
            <span>mAP50<b>{percent(evaluation?.map50)}</b></span>
            <span>Precision<b>{percent(evaluation?.precision)}</b></span>
            <span>Recall<b>{percent(evaluation?.recall)}</b></span>
            <span>F1-Score<b>{percent(evaluation?.f1)}</b></span>
          </div>
          <div class="matrix">
            <span>mAP50-95<b>{percent(evaluation?.map50_95)}</b></span>
            <span>Model<b>{evaluation?.model ? 'best.pt' : '--'}</b></span>
            <span>Data<b>{evaluation?.data ? 'valid' : '--'}</b></span>
            <span>Status<b>{evaluation ? 'Ready' : '--'}</b></span>
          </div>
        </div>
      </section>
    </section>
  </section>
</main>
