/* ═══════════════════════════════════════════
   AI Image Detector — Frontend Logic
   ═══════════════════════════════════════════ */

const dropZone    = document.getElementById('dropZone');
const fileInput   = document.getElementById('fileInput');
const previewWrap = document.getElementById('previewWrap');
const previewImg  = document.getElementById('previewImg');
const btnClear    = document.getElementById('btnClear');
const btnAnalyze  = document.getElementById('btnAnalyze');
const spinnerWrap = document.getElementById('spinnerWrap');
const errorBox    = document.getElementById('errorBox');
const results     = document.getElementById('results');

let selectedFile      = null;
let lastAnalysisData  = null;   // stored for PDF report

// ── Drag & Drop ──────────────────────────────
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

function setFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = ev => {
    previewImg.src = ev.target.result;
    previewWrap.style.display = 'block';
    dropZone.style.display    = 'none';
    btnAnalyze.disabled       = false;
    hideResults();
  };
  reader.readAsDataURL(file);
}

btnClear.addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  previewWrap.style.display = 'none';
  dropZone.style.display    = '';
  btnAnalyze.disabled       = true;
  hideResults();
});

// ── Paste from clipboard ─────────────────────
document.addEventListener('paste', e => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      setFile(item.getAsFile());
      break;
    }
  }
});

// ── Analyze ──────────────────────────────────
btnAnalyze.addEventListener('click', analyze);

async function analyze() {
  if (!selectedFile) return;
  setLoading(true);
  hideResults();
  hideError();

  const formData = new FormData();
  formData.append('image', selectedFile);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();
    if (!resp.ok || data.error) { showError(data.error || 'Bilinmeyen hata.'); return; }
    renderResults(data);
  } catch (err) {
    showError('Sunucuya bağlanılamıyor. app.py çalıştığından emin olun.');
  } finally {
    setLoading(false);
  }
}

// ── Render results ────────────────────────────
function renderResults(data) {
  lastAnalysisData = data;

  const isAI       = data.pred_idx === 1;
  const isDeepfake = data.pred_idx === 2;

  // Verdict card
  const card  = document.getElementById('verdictCard');
  const icon  = document.getElementById('verdictIcon');
  const label = document.getElementById('verdictLabel');
  const conf  = document.getElementById('verdictConf');
  const badge = document.getElementById('verdictBadge');

  card.className = 'verdict-card ' + (isDeepfake ? 'is-deepfake' : isAI ? 'is-ai' : 'is-real');
  icon.textContent  = isDeepfake ? '🎭' : isAI ? '🤖' : '📷';
  label.textContent = data.prediction;
  label.style.color = isDeepfake ? 'var(--deepfake)' : isAI ? 'var(--ai)' : 'var(--real)';
  conf.textContent  = `Güven: ${data.confidence}`;

  badge.textContent  = isDeepfake ? 'DEEPFAKE' : isAI ? 'AI ÜRETİMİ' : 'GERÇEK FOTOĞRAF';
  badge.className    = 'verdict-badge ' +
    (isDeepfake ? 'badge-verdict-deep' : isAI ? 'badge-verdict-ai' : 'badge-verdict-real');

  // Probability pills
  document.getElementById('probPills').style.display = 'flex';
  document.getElementById('pillReal').textContent  = `Real: ${(parseFloat(data.prob_real)*100).toFixed(1)}%`;
  document.getElementById('pillAi').textContent    = `AI: ${(parseFloat(data.prob_ai)*100).toFixed(1)}%`;
  document.getElementById('pillDeep').textContent  = `Deepfake: ${(parseFloat(data.prob_deepfake||0)*100).toFixed(1)}%`;

  // Images
  setImg('origImg',    data.orig_b64);
  setImg('fftImg',     data.fft_b64);
  setImg('spectrumImg',data.spectrum_b64);
  setImg('spatialCam', data.spatial_cam);
  setImg('freqCam',    data.freq_cam);

  // Analysis result card
  const pReal = (parseFloat(data.prob_real)         * 100).toFixed(1);
  const pAI   = (parseFloat(data.prob_ai)           * 100).toFixed(1);
  const pDeep = (parseFloat(data.prob_deepfake || 0)* 100).toFixed(1);
  const winPct = isDeepfake ? pDeep : isAI ? pAI : pReal;

  const arcIcon = document.getElementById('arcVerdictIcon');
  arcIcon.textContent = isDeepfake ? '🎭' : isAI ? '🤖' : '📷';
  arcIcon.className   = 'arc-verdict-icon ' +
    (isDeepfake ? 'arc-icon-deepfake' : isAI ? 'arc-icon-ai' : 'arc-icon-real');

  document.getElementById('arcPredName').textContent = data.prediction;

  const arcPill = document.getElementById('arcConfPill');
  arcPill.textContent = '%' + winPct;
  arcPill.className   = 'arc-conf-pill ' +
    (isDeepfake ? 'arc-pill-deepfake' : isAI ? 'arc-pill-ai' : 'arc-pill-real');

  document.getElementById('arcBarReal').style.width = pReal + '%';
  document.getElementById('arcBarDeep').style.width = pDeep + '%';
  document.getElementById('arcBarAI').style.width   = pAI   + '%';

  document.getElementById('arcPctReal').textContent = '%' + pReal;
  document.getElementById('arcPctDeep').textContent = '%' + pDeep;
  document.getElementById('arcPctAI').textContent   = '%' + pAI;

  // Explanation
  renderExplanation(data);

  // Report sidebar
  renderReportPanel(data);

  results.style.display = 'block';
  results.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function setImg(id, b64) {
  if (b64) document.getElementById(id).src = 'data:image/png;base64,' + b64;
}

// ── Report panel ───────────────────────────────
function renderReportPanel(data) {
  const isAI   = data.pred_idx === 1;
  const isDeep = data.pred_idx === 2;
  const a      = data.analysis || {};

  const colorClass = isDeep ? 'clr-deep' : isAI ? 'clr-ai' : 'clr-real';
  const hfPct      = a.hf_ratio  != null ? (a.hf_ratio * 100).toFixed(0) + '%' : '—';
  const srmVal     = a.srm_noise != null ? a.srm_noise.toFixed(4) : '—';
  const alpha      = a.alpha     != null ? a.alpha.toFixed(3) : '—';
  const region     = a.region    || 'merkez';
  const faceFound  = a.face_detected || false;
  const probReal   = (parseFloat(data.prob_real) * 100).toFixed(1) + '%';
  const probAI     = (parseFloat(data.prob_ai) * 100).toFixed(1) + '%';
  const probDeep   = (parseFloat(data.prob_deepfake || 0) * 100).toFixed(1) + '%';
  const aiThr      = ((data.ai_threshold || 0.4) * 100).toFixed(1) + '%';
  const dfThr      = ((data.deepfake_threshold || 0.4) * 100).toFixed(1) + '%';

  const body = document.getElementById('reportPanelBody');
  body.innerHTML = `
    <div class="report-finding">
      <span class="report-finding-label">Sınıflandırma</span>
      <span class="report-finding-value ${colorClass}">${data.prediction}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">Güven Skoru</span>
      <span class="report-finding-value clr-accent">${data.confidence}</span>
    </div>
    <div class="report-divider"></div>
    <div class="report-finding">
      <span class="report-finding-label">Gerçek Olasılığı</span>
      <span class="report-finding-value clr-real">${probReal}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">AI Olasılığı</span>
      <span class="report-finding-value clr-ai">${probAI}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">Deepfake Olasılığı</span>
      <span class="report-finding-value clr-deep">${probDeep}</span>
    </div>
    <div class="report-divider"></div>
    <div class="report-finding">
      <span class="report-finding-label">AI Eşiği</span>
      <span class="report-finding-value">${aiThr}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">Deepfake Eşiği</span>
      <span class="report-finding-value">${dfThr}</span>
    </div>
    <div class="report-divider"></div>
    <div class="report-finding">
      <span class="report-finding-label">Yüksek Frekans</span>
      <span class="report-finding-value">${hfPct}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">SRM Gürültü</span>
      <span class="report-finding-value">${srmVal}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">Odak Bölgesi</span>
      <span class="report-finding-value">${region}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">Dal Ağırlığı (α)</span>
      <span class="report-finding-value">${alpha}</span>
    </div>
    <div class="report-finding">
      <span class="report-finding-label">Yüz Tespiti</span>
      <span class="report-finding-value ${faceFound ? 'clr-real' : ''}">${faceFound ? 'Tespit edildi' : 'Tespit edilemedi'}</span>
    </div>
  `;

  // Reset report buttons
  document.getElementById('btnGenerateReport').style.display = 'flex';
  document.getElementById('reportProgress').style.display    = 'none';
  document.getElementById('btnDownloadReport').style.display = 'none';
}

// ── Generate / Download PDF ───────────────────
const btnGenerateReport = document.getElementById('btnGenerateReport');
const reportProgress    = document.getElementById('reportProgress');
const btnDownloadReport = document.getElementById('btnDownloadReport');

btnGenerateReport.addEventListener('click', async () => {
  if (!lastAnalysisData) return;

  btnGenerateReport.style.display = 'none';
  reportProgress.style.display    = 'flex';
  btnDownloadReport.style.display = 'none';

  try {
    // Server uses cached prediction — no large payload needed
    const resp = await fetch('/generate_report', { method: 'POST' });

    if (!resp.ok) {
      let errMsg = 'Bilinmeyen hata.';
      try { const e = await resp.json(); errMsg = e.error || errMsg; } catch {}
      showError('Rapor oluşturulamadı: ' + errMsg);
      return;
    }

    const blob = await resp.blob();
    const url  = URL.createObjectURL(blob);

    // Get filename from Content-Disposition if present
    const cd   = resp.headers.get('Content-Disposition') || '';
    const match = cd.match(/filename="([^"]+)"/);
    const fname = match ? match[1] : 'adli_rapor.pdf';

    btnDownloadReport.href     = url;
    btnDownloadReport.download = fname;
    btnDownloadReport.style.display = 'flex';

  } catch (err) {
    showError('Rapor oluşturma hatası: ' + err.message);
  } finally {
    reportProgress.style.display    = 'none';
    btnGenerateReport.style.display = 'flex';
  }
});

// ── Dynamic metric-driven explanation ────────────────
function renderExplanation(data) {
  const box      = document.getElementById('explanationBox');
  const isAI     = data.pred_idx === 1;
  const isDeep   = data.pred_idx === 2;
  const isReal   = data.pred_idx === 0;
  const a        = data.analysis || {};

  const probReal  = (parseFloat(data.prob_real)         * 100).toFixed(1);
  const probAI    = (parseFloat(data.prob_ai)           * 100).toFixed(1);
  const probDeep  = (parseFloat(data.prob_deepfake||0)  * 100).toFixed(1);
  const alpha     = a.alpha     != null ? a.alpha     : 0.5;
  const hfPct     = a.hf_ratio  != null ? (a.hf_ratio  * 100).toFixed(0) : '?';
  const srmVal    = a.srm_noise != null ? a.srm_noise.toFixed(3) : '?';
  const srmNum    = parseFloat(srmVal);
  const hfNum     = parseFloat(hfPct);
  const region    = a.region    || 'merkez bölge';
  const conc      = a.concentrated  || false;
  const faceFocus = a.face_focus    || false;
  const faceFound = a.face_detected || false;
  const aiThr     = ((data.ai_threshold        || 0.2634) * 100).toFixed(1);
  const dfThr     = ((data.deepfake_threshold  || 0.1812) * 100).toFixed(1);

  const bullets = [];

  // ── 1. Grad-CAM ──
  let camTitle, camText;
  if (faceFocus && faceFound) {
    camTitle = 'Yüz bölgesi — ana tetikleyici';
    camText  = `Model dikkatini <strong>yüz bölgesinde</strong> yoğunlaştırdı (OpenCV ile yüz tespit edildi).
      ${conc
        ? 'Aktivasyon dar bir alana sıkışmış — gözler, ağız veya cilt dokusundan gelen güçlü bir sinyal var.'
        : 'Aktivasyon yüz geneline dağılmış — yüzün tamamındaki doku veya ışıklandırma örüntüsü şüpheli bulundu.'
      }`;
  } else if (faceFocus) {
    camTitle = 'Üst-merkez bölge — ana tetikleyici';
    camText  = `Yüz tespit edilemedi ancak model dikkatini görüntünün <strong>üst-orta alanına</strong> (tipik yüz konumu) yöneltti.
      ${conc ? 'Konsantre aktivasyon — bu bölgedeki belirli bir özellik kararı yönlendirdi.' : 'Dikkat bu bölgeye yaygın şekilde dağılmış.'}`;
  } else {
    camTitle = `Odak bölgesi: ${region}`;
    camText  = `Model, görüntünün <strong>${region}</strong> kısmına odaklandı.
      ${conc
        ? 'Aktivasyon dar ve yoğun — bu köşedeki belirli bir yapı veya desen kararı tetikledi.'
        : 'Dikkat görüntü geneline dağılmış — yapay üretim izi tek bir bölgede değil, tüm yüzeyde.'
      }`;
  }
  bullets.push({ icon: '🎯', title: camTitle, text: camText });

  // ── 2. FFT ──
  let freqText;
  if (isAI) {
    if (hfNum > 55) {
      freqText = `FFT spektrumunda <strong>anormal düzeyde orta-yüksek frekans enerjisi (%${hfPct})</strong> saptandı.
        Diffusion modelleri ve GAN'lar bu frekans bandında periyodik desenler bırakır. Gerçek fotoğraflarda bu band genellikle %40–50 aralığındadır.`;
    } else if (hfNum > 44) {
      freqText = `Frekans dağılımı sınır değerde (%${hfPct} yüksek frekans) — yapay üretim için tipik bir aralık.
        Görsel kaliteli işlenmiş olabilir ancak spektrum profili gerçek kameradan beklenen 1/f² düşüşünü göstermiyor.`;
    } else {
      freqText = `Frekans dağılımı doğala yakın (%${hfPct}), ancak model <strong>uzamsal içerikten</strong> AI imzasını yakaladı.
        Modern diffusion modelleri frekans analizini atlatabilecek kadar fotorealistik çıktı üretiyor.`;
    }
  } else if (isDeep) {
    freqText = `Frekans spektrumu <strong>karma bir yapı</strong> sergiliyor: gerçek arka planın doğal 1/f² profili ile
      manipüle edilen yüz bölgesinin farklı spektral imzası aynı görüntüde iç içe geçmiş — deepfake'lerin tipik frekans parmak izi.`;
  } else {
    if (hfNum < 48) {
      freqText = `Frekans dağılımı doğal fotoğraflara özgü <strong>1/f² güç spektrumuna</strong> uyuyor (%${hfPct} yüksek frekans).
        Gerçek kamera lensleri bu karakteristik düşüşü üretir; AI modellerinin bu profili taklit etmesi güçtür.`;
    } else {
      freqText = `Yüksek frekans enerjisi beklenenin biraz üzerinde (%${hfPct}) — görsel ağır JPEG sıkıştırması ya da
        post-işlem görmüş olabilir. Yine de AI üretiminde görülen periyodik frekans yığılması tespit edilmedi.`;
    }
  }
  bullets.push({ icon: '📡', title: 'FFT frekans spektrumu', text: freqText });

  // ── 3. SRM ──
  let srmText;
  if (isReal) {
    if (srmNum > 0.08) {
      srmText = `SRM yüksek-geçiren filtreler <strong>doğal kamera sensörü gürültüsü</strong> tespit etti (değer: ${srmVal}).
        Gerçek CMOS/CCD sensörler her çekimde termal, elektronik ve kuantum kaynaklı rastgele gürültü ekler;
        AI modelleri bu gürültüyü taklit etmeyi öğrenemiyor.`;
    } else {
      srmText = `SRM gürültüsü düşük (${srmVal}) — görsel yoğun sıkıştırma veya gürültü azaltma filtresi görmüş olabilir.
        Buna karşın AI üretiminin bıraktığı karakteristik düzgün doku örüntüsü tespit edilmedi.`;
    }
  } else if (isAI) {
    if (srmNum < 0.06) {
      srmText = `SRM analizi <strong>aşırı düşük doku gürültüsü</strong> ortaya koydu (değer: ${srmVal}).
        Generatif modeller piksel düzeyinde pürüzsüz, "mükemmel" yüzeyler üretir. Gerçek bir fotoğrafta
        bu kadar düşük gürültü yalnızca aşırı filtreli stüdyo çekimlerinde görülür.`;
    } else {
      srmText = `SRM gürültü seviyesi orta düzeyde (${srmVal}). Gürültü dağılım profili gerçek sensörden farklı:
        AI görseller matematiksel olarak pürüzsüz bölgeler yaratır, bu SRM kanallarında okunabilir.`;
    }
  } else {
    if (srmNum > 0.10) {
      srmText = `SRM analizi <strong>yüksek ve düzensiz gürültü artefaktları</strong> saptadı (değer: ${srmVal}).
        Deepfake'lerde yüz bölgesi farklı bir kaynaktan geliyor; yüz-arka plan sınırında iki farklı gürültü
        profilinin birleşmesi bu yüksek SRM değerini yaratıyor.`;
    } else {
      srmText = `SRM profili sınır değerde (${srmVal}) — yüz bölgesi dikkatli bir blending ile arka planla birleştirilmiş.
        Gürültü değeri düşük kalsa da dağılım dokusundaki asimetri deepfake yönünde yönlendirdi.`;
    }
  }
  bullets.push({ icon: '🔬', title: 'SRM piksel gürültüsü', text: srmText });

  // ── 4. Görsel ipuçları ──
  let visualText;
  if (isAI) {
    visualText = `AI üretimi görsellerde dikkat edilmesi gereken fiziksel işaretler:
      <ul class="exp-sub-list">
        <li><strong>Cilt dokusu:</strong> Anormal pürüzsüzlük — gözenek, kırışık ve pigment lekesi yok denecek kadar az; geniş yüzey alanında tek tip doku ve hiçbir bölgede doğal cilt kusuru bulunmaması güçlü yapay üretim göstergesidir.</li>
        <li><strong>Saç ve kıl detayları:</strong> Tek tek işlenmiş gibi görünen saç telleri, şakak bölgesinde arka planla karışan ya da bulanıklaşan uçlar; saç dibi renginde veya gölgesinde doğal olmayan geçişler.</li>
        <li><strong>Yüz simetrisi:</strong> Gerçek yüzlerde doğal asimetri zorunludur — AI görsellerde sol/sağ yarı olması gerekenin ötesinde "düzgün" ve simetrik olabilir; iki göz veya kulağın orantısı neredeyse matematiksel.</li>
        <li><strong>Gözler ve catchlight:</strong> Gözbebeğindeki ışık yansıması (catchlight) sahne aydınlatmasıyla tutarsız veya iki gözde farklı açıdan geliyor; iris deseni mükemmel ve simetrik; gözbebeği boyutu eşit olmayabilir.</li>
        <li><strong>Takılar / yazı / parmaklar:</strong> Küpe, kolye, yüzük gibi takılar deforme veya fiziksel olarak imkânsız; arka plandaki yazılar bozulmuş; parmak sayısı veya eklem konumu yanlış.</li>
        <li><strong>Arka plan geometrisi:</strong> Düz çizgiler (kapı, pencere, mobilya) eğri veya kesintili; perspektif tutarsızlıkları; insan figürü ile arka plan arasında ışık uyumsuzluğu.</li>
      </ul>`;
  } else if (isDeep) {
    visualText = `Deepfake görsellerde aranacak tipik fiziksel işaretler:
      <ul class="exp-sub-list">
        <li><strong>Yüz sınırı ve geçiş hataları:</strong> Çene kenarı, alın, kulak veya boyun çevresinde blur ya da renk geçiş anomalisi; yüz maskesi ile arka plan arasında keskin veya aşırı yumuşatılmış sınır.</li>
        <li><strong>Boyun-yüz teni uyumsuzluğu:</strong> Deepfake'de yalnızca yüz değiştirildiğinden boyun tonu, omuz rengi ve yüz rengi arasında belirgin ton farkı oluşur; boyundaki damarlar veya tendon izleri yüzle uyumsuz.</li>
        <li><strong>Işıklandırma asimetrisi:</strong> Yüzdeki ışık kaynağı yönü ile arka planın ışık yönü çelişiyor; burun, çene veya alındaki gölgeler fiziksel beklentiden farklı pozisyonda.</li>
        <li><strong>Göz ve bakış tutarlılığı:</strong> Gözbebeği yönleri birbiriyle ya da sahneyle tutarsız; iris rengi veya boyutu iki gözde farklı; göz kırpma hareketi (video) doğal hızla uyuşmuyor.</li>
        <li><strong>Cilt tonu ve "maske etkisi":</strong> Yüzün farklı bölgelerinde renk tonu tutarsızlığı; yüz sanki üzerine yapıştırılmış gibi duruyor; burun deliği, göz kapağı gibi ayrıntılı bölgelerde blending hataları.</li>
        <li><strong>Saç ve sakal detayı:</strong> Yüz kılları yanlış doku katmanında — cilt üzerinde değil, üstüne eklenmiş gibi düz ve detaysız; hairline bölgesinde geçiş artefaktı.</li>
      </ul>`;
  } else {
    visualText = `Gerçek fotoğraflarda bulunması beklenen özellikler:
      <ul class="exp-sub-list">
        <li><strong>Doğal cilt kusurları:</strong> Gözenek, kırışık, pigment lekeleri ve hafif düzensizlikler beklenir — bu kusurların varlığı gerçekliğin kanıtıdır; yokluğu şüphe uyandırır.</li>
        <li><strong>Doğal yüz asimetrisi:</strong> Sol ve sağ yarı arasındaki hafif farklar, bir gözün diğerinden biraz daha küçük veya yüksek olması gerçek çekimin güvenilir göstergesidir.</li>
        <li><strong>Lens optik artefaktları:</strong> Chromatic aberration (kenar renklenme), vignette (köşe kararması) ve hafif lens distorsiyonu gerçek çekimlerde izlenebilir; AI görsellerinde bu optik hatalar bilinçli eklenmediği sürece bulunmaz.</li>
        <li><strong>Sensör gürültüsü ve catchlight:</strong> Düzensiz ve homojen dağılan sensör gürültüsü, gerçek sahne ışığıyla tutarlı tek ve belirgin bir catchlight (gözbebeği yansıması) gerçek çekimin göstergesidir.</li>
        <li><strong>Alan derinliği ve bokeh:</strong> Arka planın fizik kurallarına uygun şekilde bulanıklaşması gerçek lens fiziğini yansıtır; AI bu simülasyonu hâlâ tam olarak taklit edemiyor.</li>
        <li><strong>Renk ve ışık tutarlılığı:</strong> Tüm gölgeler tek bir tutarlı ışık kaynağından geliyor; cilt tonu alından yanağa ve çeneye doğal gradyanla geçiş yapıyor; matematiksel pürüzsüzlük yok.</li>
      </ul>`;
  }
  bullets.push({ icon: '👁️', title: 'Görsel ipuçları', text: visualText });

  // ── 5. Dal ağırlığı ──
  let branchText;
  if (alpha > 0.65) {
    branchText = `<strong>Uzamsal dal (EfficientNet-B3)</strong> ağırlıklı karar verdi (α=${alpha.toFixed(2)}).
      Görsel içerik — renk, kenar, doku, semantik yapı — frekans örüntülerinden daha belirleyici oldu.`;
  } else if (alpha < 0.35) {
    branchText = `<strong>Frekans dalı (SpectralCNN)</strong> ağırlıklı karar verdi (α=${alpha.toFixed(2)}).
      Görsel içerik aldatıcı olabilir — gözle görülmeyen frekansal imzalar belirleyici oldu.`;
  } else {
    branchText = `Her iki dal <strong>dengeli şekilde</strong> karar verdi (α=${alpha.toFixed(2)}).
      Hem görsel içerik hem frekans imzası aynı yönde sinyal gönderdi — yüksek tutarlılık.`;
  }
  bullets.push({ icon: '⚖️', title: 'Model dal ağırlığı (α)', text: branchText });

  // ── 6. Eşik özeti ──
  let scoreText;
  if (isAI) {
    scoreText = `AI skoru <strong>%${probAI}</strong> → eşiği (%${aiThr}) aştı → AI Üretimi.<br>
      Deepfake skoru %${probDeep} &lt; %${dfThr} → geçmedi.<br>
      Ham skorlar — Gerçek: %${probReal} · AI: %${probAI} · Deepfake: %${probDeep}`;
  } else if (isDeep) {
    scoreText = `Deepfake skoru <strong>%${probDeep}</strong> → eşiği (%${dfThr}) aştı → Deepfake.<br>
      Ham skorlar — Gerçek: %${probReal} · AI: %${probAI} · Deepfake: %${probDeep}`;
  } else {
    scoreText = `Deepfake %${probDeep} &lt; %${dfThr} ✓ &nbsp; AI %${probAI} &lt; %${aiThr} ✓<br>
      Hiçbir eşik aşılmadı → <strong>Gerçek Fotoğraf</strong> kararı.<br>
      Ham skorlar — Gerçek: %${probReal} · AI: %${probAI} · Deepfake: %${probDeep}`;
  }
  bullets.push({ icon: '📊', title: 'Karar eşiği ve ham skorlar', text: scoreText });

  const colorClass = isDeep ? 'exp-deepfake' : isAI ? 'exp-ai' : 'exp-real';
  box.innerHTML = `
    <div class="exp-header ${colorClass}">
      Neden bu sınıflandırma? — görsel bazlı analiz
    </div>
    <ul class="exp-bullets">
      ${bullets.map(b => `
        <li class="exp-bullet">
          <span class="exp-icon">${b.icon}</span>
          <div>
            <span class="exp-bullet-title">${b.title}</span>
            <p class="exp-bullet-text">${b.text}</p>
          </div>
        </li>
      `).join('')}
    </ul>
  `;
}

// ── Model Info Modal ──────────────────────────
const btnInfo       = document.getElementById('btnInfo');
const modalBackdrop = document.getElementById('modalBackdrop');
const modalClose    = document.getElementById('modalClose');
const modelInfoBody = document.getElementById('modelInfoBody');

btnInfo.addEventListener('click', async () => {
  modalBackdrop.classList.add('open');
  modelInfoBody.innerHTML = '<p>Yükleniyor...</p>';
  try {
    const resp = await fetch('/model_info');
    const data = await resp.json();
    if (data.error) { modelInfoBody.innerHTML = `<p>${data.error}</p>`; return; }
    const rows = [
      ['Backbone',            data.backbone],
      ['Toplam Parametre',    data.total_params],
      ['Eğitilen Param.',     data.trainable_params],
      ['Cihaz',               data.device],
      ['Checkpoint Epoch',    data.checkpoint_epoch],
      ['Checkpoint Stage',    data.checkpoint_stage],
      ['Val Loss',            data.val_metrics?.loss?.toFixed(4) ?? '—'],
      ['Val Accuracy',        data.val_metrics?.accuracy?.toFixed(4) ?? '—'],
      ['Frekans Kanalları',   data.freq_channels ? `${data.freq_channels} kanal` : '—'],
      ['Frekans Özellikleri', data.freq_features ?? '—'],
      ['Füzyon',              data.fusion ?? '—'],
      ['Augmentasyon',        data.augmentations ?? '—'],
      ['Deepfake Modeli',     data.deepfake_model ?? '—'],
    ];
    modelInfoBody.innerHTML = rows.map(([k, v]) =>
      `<div class="info-row"><span class="info-key">${k}</span><span class="info-value">${v}</span></div>`
    ).join('');
  } catch (e) {
    modelInfoBody.innerHTML = '<p>Sunucuya bağlanılamıyor.</p>';
  }
});

modalClose.addEventListener('click',  () => modalBackdrop.classList.remove('open'));
modalBackdrop.addEventListener('click', e => {
  if (e.target === modalBackdrop) modalBackdrop.classList.remove('open');
});

// ── Dataset Modal ─────────────────────────────
const btnDataset      = document.getElementById('btnDataset');
const datasetBackdrop = document.getElementById('datasetBackdrop');
const datasetClose    = document.getElementById('datasetClose');
const datasetBody     = document.getElementById('datasetBody');

btnDataset.addEventListener('click', async () => {
  datasetBackdrop.classList.add('open');
  datasetBody.innerHTML = '<p>Yükleniyor...</p>';
  try {
    const res  = await fetch('/dataset_info');
    const data = await res.json();

    function buildTable(rows, totalRow) {
      const header = `<tr>
        <th>Prefix</th><th>Model / Kaynak</th><th>Dataset</th>
        <th class="num">Train</th><th class="num">Val</th><th class="num">Test</th><th class="num">Toplam</th>
      </tr>`;
      const bodyRows = rows.map(r => `<tr>
        <td><span class="ds-prefix">${r.prefix}</span></td>
        <td>${r.type}</td>
        <td class="ds-dataset" title="${r.dataset}">${r.dataset}</td>
        <td class="num">${r.train.toLocaleString()}</td>
        <td class="num">${r.val.toLocaleString()}</td>
        <td class="num">${r.test.toLocaleString()}</td>
        <td class="num">${r.total.toLocaleString()}</td>
      </tr>`).join('');
      const tRow = `<tr class="ds-total-row">
        <td colspan="3">TOPLAM</td>
        <td class="num">${totalRow.train.toLocaleString()}</td>
        <td class="num">${totalRow.val.toLocaleString()}</td>
        <td class="num">${totalRow.test.toLocaleString()}</td>
        <td class="num">${(totalRow.train+totalRow.val+totalRow.test).toLocaleString()}</td>
      </tr>`;
      return `<table class="ds-table"><thead>${header}</thead><tbody>${bodyRows}${tRow}</tbody></table>`;
    }

    const aiTotal       = data.totals.ai;
    const realTotal     = data.totals.real;
    const deepfakeTotal = data.totals.deepfake || { train: 0, val: 0, test: 0 };
    const totalAll = (aiTotal.train + aiTotal.val + aiTotal.test)
                   + (realTotal.train + realTotal.val + realTotal.test)
                   + (deepfakeTotal.train + deepfakeTotal.val + deepfakeTotal.test);

    datasetBody.innerHTML = `
      <p class="ds-section-title">🤖 AI Görseller</p>
      ${buildTable(data.ai, aiTotal)}
      <p class="ds-section-title">📷 Gerçek Fotoğraflar</p>
      ${buildTable(data.real, realTotal)}
      ${data.deepfake && data.deepfake.length ? `
      <p class="ds-section-title">🎭 Deepfake Görseller</p>
      ${buildTable(data.deepfake, deepfakeTotal)}` : ''}
      <div class="ds-summary">
        <div class="ds-stat">
          <span class="ds-stat-val">${(aiTotal.train+aiTotal.val+aiTotal.test).toLocaleString()}</span>
          <div class="ds-stat-lbl">Toplam AI görsel</div>
        </div>
        <div class="ds-stat">
          <span class="ds-stat-val">${(realTotal.train+realTotal.val+realTotal.test).toLocaleString()}</span>
          <div class="ds-stat-lbl">Toplam gerçek görsel</div>
        </div>
        <div class="ds-stat">
          <span class="ds-stat-val">${(deepfakeTotal.train+deepfakeTotal.val+deepfakeTotal.test).toLocaleString()}</span>
          <div class="ds-stat-lbl">Toplam deepfake</div>
        </div>
        <div class="ds-stat">
          <span class="ds-stat-val">${totalAll.toLocaleString()}</span>
          <div class="ds-stat-lbl">Genel toplam</div>
        </div>
      </div>`;
  } catch (e) {
    datasetBody.innerHTML = '<p>Veri yüklenemedi.</p>';
  }
});

datasetClose.addEventListener('click', () => datasetBackdrop.classList.remove('open'));
datasetBackdrop.addEventListener('click', e => {
  if (e.target === datasetBackdrop) datasetBackdrop.classList.remove('open');
});

// ── Helpers ──────────────────────────────────
function setLoading(on) {
  spinnerWrap.style.display = on ? 'block' : 'none';
  btnAnalyze.disabled       = on;
}
function showError(msg) {
  errorBox.textContent   = msg;
  errorBox.style.display = 'block';
}
function hideError()   { errorBox.style.display  = 'none'; }
function hideResults() { results.style.display   = 'none'; }

// ── About / Benchmark Modal ───────────────────
const btnAbout      = document.getElementById('btnAbout');
const aboutBackdrop = document.getElementById('aboutBackdrop');
const aboutClose    = document.getElementById('aboutClose');

let aboutDataLoaded = false;

btnAbout.addEventListener('click', () => {
  aboutBackdrop.classList.add('open');
  if (!aboutDataLoaded) loadAboutData();
});
aboutClose.addEventListener('click', () => aboutBackdrop.classList.remove('open'));
aboutBackdrop.addEventListener('click', e => {
  if (e.target === aboutBackdrop) aboutBackdrop.classList.remove('open');
});

document.querySelectorAll('.about-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.about-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.about-tab-body').forEach(b => b.classList.add('hidden'));
    tab.classList.add('active');
    document.getElementById('tab-' + tab.dataset.tab).classList.remove('hidden');
  });
});

async function loadAboutData() {
  aboutDataLoaded = true;

  // Load model params
  try {
    const resp = await fetch('/model_info');
    const d    = await resp.json();
    if (!d.error) {
      document.getElementById('archParamsBody').innerHTML = `
        <div class="arch-params-grid">
          <div class="arch-param"><span class="arch-param-val">${d.total_params}</span><span class="arch-param-lbl">Toplam Parametre</span></div>
          <div class="arch-param"><span class="arch-param-val">${d.trainable_params}</span><span class="arch-param-lbl">Eğitilebilir Param.</span></div>
          <div class="arch-param"><span class="arch-param-val">${d.freq_channels ?? 40}</span><span class="arch-param-lbl">Frekans Kanalı</span></div>
          <div class="arch-param"><span class="arch-param-val">${d.checkpoint_epoch ?? '—'}</span><span class="arch-param-lbl">Epoch</span></div>
          <div class="arch-param"><span class="arch-param-val">${d.checkpoint_stage ?? '—'}</span><span class="arch-param-lbl">Eğitim Stage</span></div>
          <div class="arch-param"><span class="arch-param-val">${d.device ?? '—'}</span><span class="arch-param-lbl">Cihaz</span></div>
        </div>`;
    }
  } catch (_) {}

  // Load benchmark
  try {
    const resp = await fetch('/benchmark');
    const d    = await resp.json();
    if (d.error) {
      document.getElementById('benchmarkBody').innerHTML = `<p class="bench-error">${d.error}</p>`;
      return;
    }
    renderBenchmark(d);
  } catch (_) {
    document.getElementById('benchmarkBody').innerHTML = '<p class="bench-error">Benchmark verisi yüklenemedi.</p>';
  }
}

function renderBenchmark(d) {
  const thr = d.threshold_based;
  const am  = d.argmax_based;
  const cls = d.class_names || ['real', 'ai', 'deepfake'];
  const clsLabels = { real: 'Gerçek', ai: 'AI Üretimi', deepfake: 'Deepfake' };
  const clsColors = { real: 'var(--real)', ai: 'var(--ai)', deepfake: 'var(--deepfake)' };

  // Confusion matrix
  const cm     = thr.confusion_matrix;
  const maxVal = Math.max(...cm.flat());
  const cmRows = cm.map((row, i) =>
    `<tr>
      <td class="cm-label" style="color:${clsColors[cls[i]] || 'var(--text)'}">${clsLabels[cls[i]] || cls[i]}</td>
      ${row.map((v, j) => {
        const intensity = maxVal > 0 ? v / maxVal : 0;
        const bg = i === j
          ? `rgba(92,110,248,${0.15 + intensity * 0.75})`
          : `rgba(255,255,255,${intensity * 0.18})`;
        const fw = i === j ? '700' : '400';
        return `<td class="cm-cell${i===j?' cm-diag':''}" style="background:${bg};font-weight:${fw}">${v.toLocaleString()}</td>`;
      }).join('')}
    </tr>`
  ).join('');

  const cmHeader = `<tr><th></th>${cls.map(c =>
    `<th style="color:${clsColors[c] || 'var(--text)'}">${clsLabels[c] || c}</th>`
  ).join('')}</tr>`;

  // Per-class metrics table
  const pcRows = cls.map(c => {
    const m = thr.per_class[c];
    const color = clsColors[c] || 'var(--text)';
    return `<tr>
      <td style="color:${color};font-weight:700">${clsLabels[c] || c}</td>
      <td>${m.count.toLocaleString()}</td>
      <td>${(m.precision * 100).toFixed(1)}%</td>
      <td>${(m.recall * 100).toFixed(1)}%</td>
      <td>${(m.f1 * 100).toFixed(1)}%</td>
    </tr>`;
  }).join('');

  // ONNX info
  const onnxHtml = d.onnx ? `
    <div class="bench-section-title">ONNX Export</div>
    <div class="bench-onnx-row">
      <div class="bench-onnx-item"><span class="bench-onnx-val">${d.onnx.fp32_size_mb?.toFixed(1) ?? '—'} MB</span><span class="bench-onnx-lbl">FP32 ONNX</span></div>
      ${d.onnx.int8_size_mb ? `<div class="bench-onnx-item"><span class="bench-onnx-val">${d.onnx.int8_size_mb.toFixed(1)} MB</span><span class="bench-onnx-lbl">INT8 ONNX</span></div>` : ''}
      <div class="bench-onnx-item"><span class="bench-onnx-val">${d.onnx.verified ? '✓ Doğrulandı' : 'Bekliyor'}</span><span class="bench-onnx-lbl">Verifikasyon</span></div>
    </div>` : '';

  // Wild / OOD test section
  const aiThrPct  = d.thresholds ? (d.thresholds.ai * 100).toFixed(0) : '40';
  const dfThrPct  = d.thresholds ? (d.thresholds.deepfake * 100).toFixed(0) : '40';

  let wildHtml = '';
  if (d.wild_test) {
    const w = d.wild_test;
    const accDiff  = ((w.accuracy - thr.accuracy) * 100).toFixed(1);
    const f1Diff   = ((w.f1_macro - thr.f1_macro) * 100).toFixed(1);
    const diffCls  = parseFloat(accDiff) < 0 ? 'ood-drop' : 'ood-gain';

    const wildPcRows = cls.map(c => {
      const m = w.per_class[c];
      if (!m) return '';
      const color = clsColors[c] || 'var(--text)';
      return `<tr>
        <td style="color:${color};font-weight:700">${clsLabels[c] || c}</td>
        <td>${m.count.toLocaleString()}</td>
        <td>${(m.precision * 100).toFixed(1)}%</td>
        <td>${(m.recall * 100).toFixed(1)}%</td>
        <td>${(m.f1 * 100).toFixed(1)}%</td>
      </tr>`;
    }).join('');

    wildHtml = `
      <div class="bench-section-title bench-ood-title">Gerçek Dünya Testi (Wild / OOD)</div>
      <p class="bench-ood-desc">Modelin hiç görmediği, farklı kaynaklardan 3×1000 görsel — gerçek performansı yansıtır.</p>
      <div class="bench-summary-row">
        <div class="bench-kpi">
          <span class="bench-kpi-val">${(w.accuracy * 100).toFixed(1)}%</span>
          <span class="bench-kpi-lbl">Wild Accuracy</span>
          <span class="bench-kpi-sub bench-${diffCls}">${accDiff >= 0 ? '+' : ''}${accDiff}% (in-dist'e göre)</span>
        </div>
        <div class="bench-kpi">
          <span class="bench-kpi-val">${(w.f1_macro * 100).toFixed(1)}%</span>
          <span class="bench-kpi-lbl">Wild F1 Macro</span>
          <span class="bench-kpi-sub bench-${parseFloat(f1Diff) < 0 ? 'ood-drop' : 'ood-gain'}">${f1Diff >= 0 ? '+' : ''}${f1Diff}%</span>
        </div>
        <div class="bench-kpi">
          <span class="bench-kpi-val">${w.total_samples?.toLocaleString() ?? '—'}</span>
          <span class="bench-kpi-lbl">Wild Örnek</span>
          <span class="bench-kpi-sub">Hiç görülmemiş</span>
        </div>
        <div class="bench-kpi">
          <span class="bench-kpi-val">${Math.abs(parseFloat(accDiff)).toFixed(1)}%</span>
          <span class="bench-kpi-lbl">OOD Açığı</span>
          <span class="bench-kpi-sub">In-dist – Wild farkı</span>
        </div>
      </div>

      <div class="bench-section-title">Wild Sınıf Bazlı Metrikler</div>
      <table class="bench-pc-table">
        <thead><tr><th>Sınıf</th><th>Örnek</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
        <tbody>${wildPcRows}</tbody>
      </table>

      <div class="bench-ood-compare-wrap">
        <div class="bench-section-title">In-Distribution vs Wild/OOD Karşılaştırma</div>
        <table class="bench-pc-table">
          <thead><tr><th>Metrik</th><th>In-Dist Test</th><th>Wild/OOD Test</th><th>Fark</th></tr></thead>
          <tbody>
            <tr><td>Accuracy</td><td>${(thr.accuracy*100).toFixed(2)}%</td><td>${(w.accuracy*100).toFixed(2)}%</td><td class="bench-${parseFloat(((w.accuracy-thr.accuracy)*100).toFixed(1))<0?'ood-drop':'ood-gain'}">${((w.accuracy-thr.accuracy)*100).toFixed(1) >= 0 ? '+' : ''}${((w.accuracy-thr.accuracy)*100).toFixed(1)}%</td></tr>
            <tr><td>F1 Macro</td><td>${(thr.f1_macro*100).toFixed(2)}%</td><td>${(w.f1_macro*100).toFixed(2)}%</td><td class="bench-${parseFloat(((w.f1_macro-thr.f1_macro)*100).toFixed(1))<0?'ood-drop':'ood-gain'}">${((w.f1_macro-thr.f1_macro)*100).toFixed(1) >= 0 ? '+' : ''}${((w.f1_macro-thr.f1_macro)*100).toFixed(1)}%</td></tr>
            <tr><td>Precision</td><td>${(thr.precision_macro*100).toFixed(2)}%</td><td>${(w.precision_macro*100).toFixed(2)}%</td><td class="bench-${parseFloat(((w.precision_macro-thr.precision_macro)*100).toFixed(1))<0?'ood-drop':'ood-gain'}">${((w.precision_macro-thr.precision_macro)*100).toFixed(1) >= 0 ? '+' : ''}${((w.precision_macro-thr.precision_macro)*100).toFixed(1)}%</td></tr>
            <tr><td>Recall</td><td>${(thr.recall_macro*100).toFixed(2)}%</td><td>${(w.recall_macro*100).toFixed(2)}%</td><td class="bench-${parseFloat(((w.recall_macro-thr.recall_macro)*100).toFixed(1))<0?'ood-drop':'ood-gain'}">${((w.recall_macro-thr.recall_macro)*100).toFixed(1) >= 0 ? '+' : ''}${((w.recall_macro-thr.recall_macro)*100).toFixed(1)}%</td></tr>
          </tbody>
        </table>
      </div>
    `;
  }

  document.getElementById('benchmarkBody').innerHTML = `
    <div class="bench-summary-row">
      <div class="bench-kpi">
        <span class="bench-kpi-val">${(thr.accuracy * 100).toFixed(1)}%</span>
        <span class="bench-kpi-lbl">Test Accuracy</span>
        <span class="bench-kpi-sub">Eşik tabanlı</span>
      </div>
      <div class="bench-kpi">
        <span class="bench-kpi-val">${(thr.f1_macro * 100).toFixed(1)}%</span>
        <span class="bench-kpi-lbl">F1 Macro</span>
        <span class="bench-kpi-sub">3 sınıf ortalaması</span>
      </div>
      <div class="bench-kpi">
        <span class="bench-kpi-val">${(thr.precision_macro * 100).toFixed(1)}%</span>
        <span class="bench-kpi-lbl">Precision Macro</span>
        <span class="bench-kpi-sub">3 sınıf ortalaması</span>
      </div>
      <div class="bench-kpi">
        <span class="bench-kpi-val">${d.total_samples?.toLocaleString() ?? '—'}</span>
        <span class="bench-kpi-lbl">Test Örneği</span>
        <span class="bench-kpi-sub">Dengeli 3-sınıf</span>
      </div>
    </div>

    <div class="bench-section-title">Karışıklık Matrisi (Threshold Tabanlı)</div>
    <div class="bench-cm-wrap">
      <table class="bench-cm">
        <thead>${cmHeader}</thead>
        <tbody>${cmRows}</tbody>
      </table>
      <p class="bench-cm-note">Satırlar: gerçek sınıf &nbsp;|&nbsp; Sütunlar: tahmin edilen sınıf &nbsp;|&nbsp; Köşegen: doğru tahminler</p>
    </div>

    <div class="bench-section-title">Sınıf Bazlı Metrikler</div>
    <table class="bench-pc-table">
      <thead><tr><th>Sınıf</th><th>Örnek</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>${pcRows}</tbody>
    </table>

    <div class="bench-methods-row">
      <div class="bench-method">
        <span class="bench-method-label">Eşik Tabanlı (AI≥${aiThrPct}% / DF≥${dfThrPct}%)</span>
        <span class="bench-method-val">${(thr.accuracy * 100).toFixed(2)}% acc &nbsp;·&nbsp; ${(thr.f1_macro * 100).toFixed(2)}% F1</span>
      </div>
      <div class="bench-method">
        <span class="bench-method-label">Argmax (en yüksek skor)</span>
        <span class="bench-method-val">${(am.accuracy * 100).toFixed(2)}% acc &nbsp;·&nbsp; ${(am.f1_macro * 100).toFixed(2)}% F1</span>
      </div>
    </div>

    ${wildHtml}
    ${onnxHtml}
  `;
}
