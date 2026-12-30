const {worker, model} = document.currentScript.dataset;
const engine = new Worker(worker);
const weights = fetch(model).then(async response => {
    if (!response.ok) throw Error("Connect 4 weights unavailable");
    const buffer = await response.arrayBuffer();
    engine.postMessage(buffer, [buffer]);
});
window.connect4AI = {
    column: 0,
    async startSearch(position) {
        this.column = 0;
        this.started = performance.now();
        await weights;
        engine.postMessage(position);
    }
};
engine.onmessage = ({data}) => Object.assign(window.connect4AI, data);
