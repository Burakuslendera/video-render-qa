import { Config } from '@remotion/cli/config';
import { applyStyleKitConfig } from '../../../src/config.js';

Config.setOverwriteOutput(true);
applyStyleKitConfig(Config, { profile: 'channel-strict' });
