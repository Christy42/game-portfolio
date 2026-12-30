// This worker mirrors PositionPlayer. Only the root uses policy ordering.
// All leaves are six drops away, so the input stays in the root player's perspective.
const order = [3, 2, 4, 1, 5, 0, 6];
const board = new Int8Array(42);
const bottom = new Int32Array(7);
const cache = new Map();

// Precompute valid kernel offsets for zero-padded 3x3 convolutions.
const patches = Array.from(board, (_, i) => {
    const patch = [];
    for (let k = 0; k < 9; k++) {
        const x = i % 7 + k % 3 - 1;
        const y = Math.floor(i / 7) + Math.floor(k / 3) - 1;
        if (x >= 0 && x < 7 && y >= 0 && y < 6) patch.push([y * 7 + x, k]);
    }
    return patch;
});

function network(buffer) {
    const data = new Float32Array(buffer);
    let offset = 0;
    function layer(inputs, outputs) {
        const weights = data.subarray(offset, offset + inputs * outputs);
        offset += inputs * outputs;
        const bias = data.subarray(offset, offset + outputs);
        offset += outputs;
        return {weights, bias};
    }
    const first = layer(9, 32);
    const second = layer(288, 64);
    const policy = [layer(2688, 128), layer(128, 7)];
    const value = [layer(2688, 64), layer(64, 1)];
    if (offset !== data.length) throw Error("Unexpected Connect 4 model size");

    // Group weights by input so zero ReLU activations skip all 64 outputs.
    const kernel = new Float32Array(second.weights.length);
    for (let i = 0; i < 288; i++) {
        for (let j = 0; j < 64; j++) kernel[i * 64 + j] = second.weights[j * 288 + i];
    }
    const features = new Float32Array(2688);
    const sums = new Float32Array(64);
    function dense(input, {weights, bias}, relu) {
        const result = bias.slice();
        for (let j = 0; j < result.length; j++) {
            let sum = result[j];
            for (let i = 0; i < input.length; i++) sum += weights[j * input.length + i] * input[i];
            result[j] = relu ? Math.max(0, sum) : sum;
        }
        return result;
    }
    return function predict(root) {
        features.fill(0);
        for (let i = 0; i < 42; i++) {
            for (let c = 0; c < 32; c++) {
                let v = first.bias[c];
                for (const [pos, k] of patches[i]) v += board[pos] * first.weights[c * 9 + k];
                if (v <= 0) continue;
                // Reverse the kernel offset when scattering to neighboring outputs.
                for (const [pos, k] of patches[i]) {
                    const base = (c * 9 + 8 - k) * 64;
                    const dest = pos * 64;
                    for (let j = 0; j < 64; j++) features[dest + j] += kernel[base + j] * v;
                }
            }
        }
        const flat = new Float32Array(2688);
        for (let i = 0; i < 42; i++) {
            for (let j = 0; j < 64; j++) flat[j * 42 + i] = Math.max(0, features[i * 64 + j] + second.bias[j]);
        }
        const [hidden, output] = root ? policy : value;
        const scores = dense(dense(flat, hidden, true), output, false);
        return root ? scores : Math.tanh(scores[0]);
    };
}

function won(pos, side) {
    for (const step of [1, 7, 6, 8]) {
        let count = 1;
        for (const delta of [step, -step]) {
            for (let i = pos + delta; board[i] === side; i += delta) {
                if (Math.abs(i % 7 - (i - delta) % 7) > 1) break;
                count++;
            }
        }
        if (count >= 4) return true;
    }
    return false;
}

function search(predict, side, depth, alpha, beta, empty, last) {
    if (won(last, -side)) return -10000 - depth;
    if (!empty) return 0;
    if (!depth) {
        const key = String.fromCharCode(...board);
        if (!cache.has(key)) {
            if (cache.size >= 16384) cache.delete(cache.keys().next().value);
            cache.set(key, predict(false));
        }
        return cache.get(key);
    }
    let best = -Infinity;
    for (const col of order) {
        if (bottom[col] < 0) continue;
        best = Math.max(best, drop(predict, col, side, depth, alpha, beta, empty));
        alpha = Math.max(alpha, best);
        if (alpha >= beta) break;
    }
    return best;
}

function drop(predict, col, side, depth, alpha, beta, empty) {
    const pos = bottom[col];
    board[pos] = side;
    bottom[col] -= 7;
    const score = -search(predict, -side, depth - 1, -beta, -alpha, empty - 1, pos);
    bottom[col] += 7;
    board[pos] = 0;
    return score;
}

let predict;
onmessage = ({data}) => {
    if (data instanceof ArrayBuffer) {
        predict = network(data);
        return;
    }
    const start = performance.now();
    board.set(JSON.parse(data));
    const empty = board.filter(cell => !cell).length;
    const scores = predict(true);
    const legal = [];
    for (let col = 0; col < 7; col++) {
        bottom[col] = 35 + col;
        while (bottom[col] >= 0 && board[bottom[col]]) bottom[col] -= 7;
        if (bottom[col] >= 0) legal.push(col);
    }
    legal.sort((a, b) => scores[b] - scores[a]);
    // Keep the live depth-six decision independent of the comparison.
    function choose(depth) {
        let best = -Infinity, column = 0;
        for (const col of legal) {
            const score = drop(predict, col, 1, depth, best, Infinity, empty);
            if (score > best) {
                best = score;
                column = col + 1;
            }
        }
        const outcome = best >= 10000 ? "forced win" : best <= -10000 ? "forced loss" : "no forced win or loss found";
        return {column, outcome};
    }
    const six = choose(6);
    const searchMs = performance.now() - start;
    const four = choose(4);
    const ranking = legal.slice(0, 3).map(c => c + 1);
    postMessage({column: six.column, searchMs, explanation: JSON.stringify({ranking, four, six})});
};
