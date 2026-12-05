import { Composition } from 'remotion';

const Blurred = () => <div style={{ width: '100%', height: '100%', filter: 'blur(4px)' }} />;

export const Root = () => <Composition id="Empty" component={Blurred} durationInFrames={3} fps={30} width={320} height={180} />;
