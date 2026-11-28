(() => {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const cases = window.VISCO_CASES;
    if (!Array.isArray(cases) || cases.length !== 30) {
        $('load-error').textContent = '案例数据未加载。请在完整的查看器目录中打开 index.html。';
        $('load-error').hidden = false;
        return;
    }
    window.VISCO_VOCAB = {};
    const sources = {gqa: 'GQA', textcap: 'TextCaps', textvqa: 'TextVQA'};
    const entropyMaximum = Math.log(32064);
    const canvasIds = ['original-canvas', 'attention-canvas', 'direct-canvas', 'norm-canvas'];
    const canvases = canvasIds.map($);
    const state = {item: null, filtered: cases, token: -1, patch: 0, pictures: {}, vocabulary: null};
    const vocabularyPromises = new Map();
    const attentionPalette = [[40,21,54],[155,40,100],[237,103,68],[255,231,102]];
    const entropyPalette = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];

    const decimal = (n, digits = 3) => Number(n).toFixed(digits);
    const percent = (n, digits = 2) => `${decimal(n * 100, digits)}%`;
    const serial = (n) => String(n).padStart(2, '0');
    const tokenText = (s) => s === '▁' ? '▁（空格）' : s;

    function element(tag, text, className) {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        if (className) node.className = className;
        return node;
    }

    function option(value, label) {
        const node = element('option', label);
        node.value = value;
        return node;
    }

    function initMean(item) {
        if (item.meanAttention) return;
        const inclusive = item.attention.filter((_, i) => item.keep[i]);
        item.meanAttention = Array.from({length: 576}, (_, i) =>
            inclusive.reduce((sum, row) => sum + row[i], 0) / inclusive.length);
        item.meanTop8 = Array.from({length: 576}, (_, i) => i)
            .sort((a, b) => item.meanAttention[b] - item.meanAttention[a] || a - b).slice(0, 8);
    }

    function viewAttention() {
        const item = state.item;
        return state.token < 0 ? item.meanAttention : item.attention[state.token];
    }

    function viewTop() {
        const item = state.item;
        return state.token < 0 ? item.meanTop8 : item.top8[state.token];
    }

    function makeTaskButton(item) {
        const button = element('button', undefined, 'case-button');
        button.type = 'button';
        button.dataset.case = item.id;
        button.setAttribute('aria-current', item === state.item ? 'true' : 'false');
        button.setAttribute('aria-label', `第${item.number}题，${item.id}，${item.correct ? '正确' : '错误'}`);
        button.title = item.question;
        const number = element('span', serial(item.number), 'case-number');
        const answer = element('span', item.answer, 'case-answer');
        answer.append(element('small', `${sources[item.source]} · ${item.id.slice(-4)}`));
        const mark = element('span', item.correct ? '✓' : '×', `case-mark ${item.correct ? 'good' : 'bad'}`);
        mark.setAttribute('aria-hidden','true');
        button.append(number, answer, mark);
        button.addEventListener('click', () => chooseCase(item));
        return button;
    }

    function drawNavigation() {
        const list = $('case-list');
        const jump = $('question-jump');
        list.replaceChildren();
        jump.replaceChildren();
        if (!state.filtered.length) {
            list.append(element('p','没有符合条件的题目。','empty-list'));
            jump.append(option('','没有符合条件的题目'));
        }
        for (const item of state.filtered) {
            list.append(makeTaskButton(item));
            jump.append(option(item.id, `第 ${item.number} 题 · ${item.id.slice(-4)}`));
        }
        if (state.item) jump.value = state.item.id;
        jump.disabled = !state.filtered.length;
        $('list-count').textContent = `${state.filtered.length} / 30`;
        updateNavigationSelection();
    }

    function updateNavigationSelection() {
        const index = state.filtered.indexOf(state.item);
        $('previous').disabled = index <= 0;
        $('next').disabled = index < 0 || index >= state.filtered.length - 1;
        $('question-progress').textContent = state.item ? `第 ${state.item.number} / 30 题` : '未选中题目';
        for (const button of $('case-list').querySelectorAll('button')) {
            button.setAttribute('aria-current', String(button.dataset.case === state.item?.id));
        }
        if (index >= 0) $('question-jump').value = state.item.id;
    }

    function applyFilters() {
        const query = $('search').value.trim().toLowerCase();
        const source = $('source').value;
        const correctness = $('correctness').value;
        state.filtered = cases.filter((item) => {
            const text = `${item.id} 第${item.number}题 ${item.question} ${item.reference} ${item.answer}`.toLowerCase();
            const questionNumber = query.match(/^#?(\d{1,2})$/);
            return (!query || text.includes(query) || (questionNumber && Number(questionNumber[1]) === item.number)) &&
                (!source || item.source === source) && (!correctness || item.correct === (correctness === 'correct'));
        });
        drawNavigation();
        if (!state.filtered.includes(state.item) && state.filtered.length) chooseCase(state.filtered[0]);
        if (!state.filtered.length) {
            state.item = null;
            $('case-content').hidden = true;
            updateNavigationSelection();
        }
    }

    function imageIntoState(item, key, path) {
        const image = new Image();
        image.onload = () => {
            if (state.item !== item) return;
            state.pictures[key] = image;
            drawMaps();
        };
        image.onerror = () => {
            if (state.item !== item) return;
            $('load-error').textContent = '有图像未能加载。请检查查看器的 assets 文件夹。';
            $('load-error').hidden = false;
        };
        image.src = path;
    }

    function vocabularyFor(item) {
        if (!vocabularyPromises.has(item.id)) {
            const request = new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.src = `assets/${item.id}-vocab.js`;
                script.onload = () => window.VISCO_VOCAB[item.id] ? resolve(window.VISCO_VOCAB[item.id]) : reject(new Error('missing vocabulary'));
                script.onerror = () => reject(new Error('vocabulary file unavailable'));
                document.head.append(script);
            });
            vocabularyPromises.set(item.id, request);
        }
        return vocabularyPromises.get(item.id);
    }

    function chooseCase(item) {
        if (!item || item === state.item) return;
        state.item = item;
        state.token = -1;
        state.vocabulary = null;
        state.pictures = {};
        initMean(item);
        state.patch = item.meanTop8[0];
        $('case-content').hidden = false;
        $('load-error').hidden = true;
        $('case-source').textContent = sources[item.source];
        $('case-id').textContent = item.id;
        $('case-verdict').textContent = item.correct ? '原标正确' : '原标错误';
        $('case-verdict').className = `verdict ${item.correct ? 'good' : 'bad'}`;
        $('question').textContent = item.question;
        $('answer').textContent = item.answer;
        $('reference').textContent = item.reference;
        $('image-original').href = item.original;
        $('original-size').textContent = `${item.size[0]} × ${item.size[1]}`;
        $('bbox-area').textContent = percent(item.area);
        $('bbox-top').textContent = percent(item.tokenTop8Overlap);
        $('bbox-coordinates').textContent = '模型坐标 [' + item.box.map((v) => decimal(v, 1)).join(', ') + ']';
        const target = $('target-token');
        target.replaceChildren(option(-1,'答案 Token 平均'));
        item.tokens.forEach((t, i) => {
            if (t.included) target.append(option(i, `${i + 1} · ${tokenText(t.raw)}`));
        });
        drawTokenTable();
        drawScoreTable();
        updateNavigationSelection();
        const active = $('case-list').querySelector('[aria-current="true"]');
        active?.scrollIntoView({block: 'nearest', inline: 'nearest'});
        if (location.hash !== `#${item.id}`) history.replaceState(null, '', `#${item.id}`);
        drawAttentionNumbers();
        drawPatchDetails();
        drawMaps();
        imageIntoState(item, 'original', item.original);
        imageIntoState(item, 'model', item.model);
        vocabularyFor(item).then((vocab) => {
            if (state.item !== item) return;
            state.vocabulary = vocab;
            drawVocabulary();
        }).catch(() => {
            if (state.item !== item) return;
            messageRow($('patch-vocab'), '当前案例的词表文件无法加载。', 2);
        });
    }

    function drawTokenTable() {
        const body = $('token-rows');
        body.replaceChildren();
        state.item.tokens.forEach((token, i) => {
            const row = element('tr');
            const word = element('td');
            if (token.included) {
                const button = element('button', tokenText(token.raw), 'token-picker');
                button.type = 'button';
                button.setAttribute('aria-pressed', String(state.token === i));
                button.addEventListener('click', () => setToken(state.token === i ? -1 : i, true));
                word.append(button);
            } else {
                word.append(element('span', tokenText(token.raw), 'mono'), element('span','未参与平均','token-excluded'));
            }
            row.append(word, element('td', token.position), element('td', `${decimal(token.output)} nats`),
                element('td', `${decimal(token.patch)} nats`), element('td', `${decimal(token.vauq)} bits`));
            body.append(row);
        });
    }

    function drawScoreTable() {
        const body = $('score-rows');
        body.replaceChildren();
        for (const score of state.item.scores) {
            const row = element('tr');
            row.append(element('td', score.label), element('td', `${decimal(score.value)} ${score.unit}`), element('td', `${score.rank}/30`));
            body.append(row);
        }
    }

    function setToken(value, refocus = false) {
        state.token = value;
        $('target-token').value = value;
        drawTokenTable();
        if (refocus && value >= 0) $('token-rows').querySelector('[aria-pressed="true"]')?.focus();
        drawAttentionNumbers();
        drawPatchDetails();
        drawMaps();
    }

    function drawAttentionNumbers() {
        const attention = viewAttention();
        const mass = attention.reduce((sum, weight, i) => sum + weight * state.item.bbox[i], 0);
        $('bbox-attention').textContent = percent(mass);
        $('attention-scale').textContent = percent(Math.max(...attention));
        $('attention-view').textContent = state.token < 0 ? '答案平均' : `Token ${state.token + 1}`;
    }

    function setPatch(id) {
        if (!Number.isInteger(id) || id < 0 || id >= 576) return;
        state.patch = id;
        drawPatchDetails();
        drawMaps();
    }

    function drawPatchDetails() {
        const item = state.item;
        const i = state.patch;
        $('patch-number').value = i;
        $('patch-coordinates').textContent = `行 ${Math.floor(i / 24)} · 列 ${i % 24}`;
        $('patch-attention').textContent = percent(viewAttention()[i]);
        $('patch-overlap').textContent = `${percent(item.bbox[i],1)} / ${percent(item.padding[i],1)}`;
        $('patch-entropy').textContent = `${decimal(item.entropy[0][i])} / ${decimal(item.entropy[1][i])}`;
        drawVocabulary();
    }

    function messageRow(body, message, columns) {
        const row = element('tr');
        const cell = element('td', message);
        cell.colSpan = columns;
        row.append(cell);
        body.replaceChildren(row);
    }

    function drawVocabulary() {
        const body = $('patch-vocab');
        if (!state.vocabulary) {
            messageRow(body, '读取词表…', 2);
            return;
        }
        const {labels, branches} = state.vocabulary;
        const [direct, norm] = branches.map((branch) => branch[state.patch]);
        body.replaceChildren();
        for (let rank = 0; rank < 10; rank++) {
            const row = element('tr');
            for (const values of [direct, norm]) {
                const i = rank * 2;
                const cell = element('td', `${rank + 1}. ${labels[values[i]]}`);
                cell.append(element('small', percent(values[i + 1], 3)));
                row.append(cell);
            }
            body.append(row);
        }
    }

    function colorAt(value, palette) {
        const k = Math.min(1, Math.max(0, value)) * (palette.length - 1);
        const lower = Math.min(palette.length - 2, Math.floor(k));
        return palette[lower].map((a, i) => Math.round(a + (palette[lower + 1][i] - a) * (k - lower)));
    }

    function cellBounds(index) {
        return [(index % 24) * 14, Math.floor(index / 24) * 14];
    }

    function drawMaps() {
        const item = state.item;
        if (!item) return;
        const attention = viewAttention();
        const max = Math.max(...attention);
        const top = viewTop();
        const [x0,y0,x1,y1] = item.contentBox;
        for (let i = 0; i < canvases.length; i++) {
            const ctx = canvases[i].getContext('2d');
            ctx.fillStyle = '#182630';
            ctx.fillRect(0, 0, 336, 336);
            if (i === 0 && state.pictures.original) {
                ctx.drawImage(state.pictures.original, x0, y0, x1 - x0, y1 - y0);
            } else if (i !== 0 && state.pictures.model) {
                ctx.drawImage(state.pictures.model, 0, 0, 336, 336);
            }
            if (i !== 0) {
                for (let patch = 0; patch < 576; patch++) {
                    const [x,y] = cellBounds(patch);
                    const value = i === 1 ? Math.sqrt(attention[patch] / max) : item.entropy[i - 2][patch] / entropyMaximum;
                    const palette = i === 1 ? attentionPalette : entropyPalette;
                    const opacity = i === 1 ? .08 + value * .78 : .75;
                    ctx.fillStyle = `rgba(${colorAt(value, palette).join(',')},${opacity})`;
                    ctx.fillRect(x, y, 14, 14);
                }
            }
            if ($('show-grid').checked) {
                ctx.strokeStyle = '#ffffff65';
                ctx.lineWidth = 0.65;
                ctx.beginPath();
                for (let j = 1; j < 24; j++) {
                    ctx.moveTo(j * 14, 0); ctx.lineTo(j * 14, 336);
                    ctx.moveTo(0, j * 14); ctx.lineTo(336, j * 14);
                }
                ctx.stroke();
            }
            if ($('show-top').checked && i !== 0) {
                ctx.strokeStyle = '#48e6ff';
                ctx.lineWidth = 1.3;
                for (const p of top) {
                    const [x,y] = cellBounds(p);
                    ctx.strokeRect(x+1, y+1, 12, 12);
                }
            }
            if ($('show-box').checked) {
                const [left, upper, right, lower] = item.box.map((x) => Math.max(1, Math.min(x, 335)));
                ctx.strokeStyle = '#111a24';
                ctx.lineWidth = 3.5;
                ctx.strokeRect(left, upper, right - left, lower - upper);
                ctx.strokeStyle = '#ff454b';
                ctx.lineWidth = 2;
                ctx.strokeRect(left, upper, right - left, lower - upper);
            }
            const [x,y] = cellBounds(state.patch);
            ctx.strokeStyle = '#101e28';
            ctx.lineWidth = 3.8;
            ctx.strokeRect(x+1.65, y+1.65, 10.7, 10.7);
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 2;
            ctx.strokeRect(x+1.65, y+1.65, 10.7, 10.7);
        }
    }

    $('search').addEventListener('input', applyFilters);
    $('source').addEventListener('change', applyFilters);
    $('correctness').addEventListener('change', applyFilters);
    $('question-jump').addEventListener('change', (event) => chooseCase(state.filtered.find((i) => i.id === event.target.value)));
    $('previous').addEventListener('click', () => chooseCase(state.filtered[state.filtered.indexOf(state.item) - 1]));
    $('next').addEventListener('click', () => chooseCase(state.filtered[state.filtered.indexOf(state.item) + 1]));
    $('target-token').addEventListener('change', (event) => setToken(Number(event.target.value)));
    $('patch-number').addEventListener('change', (event) => {
        const n = event.target.valueAsNumber;
        if (Number.isInteger(n) && n >= 0 && n < 576) setPatch(n);
        else event.target.value = state.patch;
    });
    $('peak-patch').addEventListener('click', () => setPatch(viewTop()[0]));
    for (const id of ['show-box','show-top','show-grid']) $(id).addEventListener('change', drawMaps);
    for (const canvas of canvases) {
        canvas.addEventListener('click', (event) => {
            const rect = canvas.getBoundingClientRect();
            const row = Math.min(23, Math.max(0, Math.floor(24 * (event.clientY - rect.top) / rect.height)));
            const col = Math.min(23, Math.max(0, Math.floor(24 * (event.clientX - rect.left) / rect.width)));
            setPatch(row * 24 + col);
        });
        canvas.addEventListener('keydown', (event) => {
            const row = Math.floor(state.patch / 24);
            const col = state.patch % 24;
            const key = event.key;
            if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(key)) return;
            event.preventDefault();
            const nextRow = Math.min(23, Math.max(0, row + (key === 'ArrowDown' ? 1 : key === 'ArrowUp' ? -1 : 0)));
            const nextCol = Math.min(23, Math.max(0, col + (key === 'ArrowRight' ? 1 : key === 'ArrowLeft' ? -1 : 0)));
            setPatch(nextRow * 24 + nextCol);
        });
    }

    drawNavigation();
    chooseCase(cases.find((item) => `#${item.id}` === location.hash) || cases[0]);
})();
