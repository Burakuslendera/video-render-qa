import { Composition } from 'remotion';

const Empty = () => <div style={{ width: '100%', height: '100%', background: '#ddd' }} />;

export const Root = () => <Composition id="Empty" component={Empty} durationInFrames={3} fps={30} width={320} height={180} />;
