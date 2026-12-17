import assert from 'node:assert/strict';

export default function () {
	const { buildInfo } = this._module;
	assert.equal(buildInfo.fromBuildModule, 'hook');
	buildInfo.trail = [...buildInfo.trail, "worker"];
	buildInfo.nested.items.push("worker");
	buildInfo.parallel = this.parallel;
	buildInfo.workerSet = new Set(["w1", "w2"]);
	buildInfo.workerLarge = { payload: "w".repeat(1024) };
	buildInfo.workerLargeNumber = 2 ** 53;
	buildInfo.workerExactFloat = 1.5777777777770001;
	buildInfo.workerLoneSurrogate = "😀".slice(0, 1);
	this.addBuildDependency("./build.txt");
	return `module.exports = ${this.parallel}`;
};
